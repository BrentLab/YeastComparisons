"""Assemble individual panel SVGs into one multi-panel figure SVG.

    uv run scripts/assemble_panels.py <spec.json> [out.svg]

Spec (JSON)::

    {
      "dir": "/path/with/panel/svgs",          # panel files are resolved against this
      "out": "Fig1_assembled.svg",             # default output (relative to "dir"'s parent if no out arg)
      "width": 1260,                           # figure width in user units
      "pad": 8,                                # white margin around the figure
      "band": 40,                              # strip above each row that holds the panel letters
      "letter": {"size": 28, "weight": "bold", "dx": 4, "dy": 30},
      "rows": [
        {"height": 480,                        # cell height; every cell in the row has this size
         "cells": [
           {"file": "Fig1B_....svg", "label": "B", "x": 0, "w": 420,
            "scale": 1.0, "align": "topleft"}   # align: topleft | top | center
         ]}
      ]
    }

Optional cell keys: "scale"; "align" (topleft | top | center); "crop_top"/"crop_bottom" on a row; for a Plotly panel "letter_over_ylabel" puts the
panel letter over its y-axis title instead of at the cell's left edge; for a matplotlib panel
"title_match" (start of its own title text) + "title_y" (baseline, in cell units) move that title out of the panel to a
fixed height, centred over the cell, so it lines up with the Plotly titles beside it; "trim_top" says how much blank sits
above the panel's real content so centring ignores it.

Conventions (see notes/assemble-panels-log.md for why):

* **User units are 1:1 with each panel's own viewBox** (scale 1 unless "scale" is given), so type
  sizes stay what the panel script chose. Plotly panels are px, matplotlib panels pt, and
  Illustrator treats both as points.
* Comparable panels share one cell size ("w" x row "height"); content smaller than its cell is
  placed by "align" so panel edges line up.
* Every id in a panel (clipPath, gradients, ...) is prefixed per panel so panels cannot collide.
* Letters are live ``<text>`` (Arial, black), at the upper left of each cell's band.
"""

from __future__ import annotations

import json
import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

SVG = "http://www.w3.org/2000/svg"
XLINK = "http://www.w3.org/1999/xlink"
ET.register_namespace("", SVG)
ET.register_namespace("xlink", XLINK)


def prefix_ids(text: str, prefix: str) -> str:
    """Prefix every ``id`` in an SVG document, and every reference to it."""
    ids = sorted(set(re.findall(r'\bid="([^"]+)"', text)), key=len, reverse=True)
    for i in ids:
        text = text.replace(f'id="{i}"', f'id="{prefix}{i}"')
        text = text.replace(f"url(#{i})", f"url(#{prefix}{i})")
        text = text.replace(f'href="#{i}"', f'href="#{prefix}{i}"')
        text = text.replace(f"url('#{i}')", f"url('#{prefix}{i}')")
        text = text.replace(f'url("#{i}")', f'url("#{prefix}{i}")')
    return text


_BOX_RE = re.compile(r"M[^M]*Z")


def split_plotly_box_fills(kids: list[ET.Element]) -> int:
    """Draw each Plotly box's shading as its own fill-only path.

    Plotly draws a box, its median and its whiskers as ONE path (one closed rectangle
    plus several open line sub-paths) that carries both the fill and the stroke. Some
    renderers (and Illustrator's compound-path handling) do not fill such a path
    reliably, so shade the closed rectangle in a separate path with no stroke and keep
    the original path for the outline only. Returns the number of boxes split.
    """
    n = 0
    for parent in [e for k in kids for e in k.iter()]:
        for i, el in enumerate(list(parent)):
            if el.tag != f"{{{SVG}}}path" or "box" not in (el.get("class") or "").split():
                continue
            m = _BOX_RE.search(el.get("d", ""))
            style = el.get("style", "")
            fill = re.search(r"(?<![-\w])fill:\s*([^;]+);", style)
            op = re.search(r"fill-opacity:\s*([^;]+);", style)
            if not (m and fill) or fill.group(1).strip() == "none":
                continue
            shade = ET.Element(
                f"{{{SVG}}}path",
                {
                    "class": "box-fill",
                    "d": m.group(0),
                    "style": f"fill: {fill.group(1).strip()}; fill-opacity: {op.group(1).strip() if op else 1}; stroke: none;",
                },
            )
            parent.insert(i, shade)
            el.set("style", re.sub(r"(?<![-\w])fill:\s*[^;]+;", "fill: none;", style))
            n += 1
    return n


def pop_title(kids: list[ET.Element], match: str) -> tuple[str, float] | None:
    """Remove the matplotlib text group whose string starts with ``match``; return (text, centre x)."""
    for parent in [e for k in kids for e in k.iter()]:
        for el in list(parent):
            txt = "".join(el.itertext()).strip()
            if el.tag == f"{{{SVG}}}g" and txt.startswith(match) and re.search(r"text_\d+$", el.get("id") or ""):
                parent.remove(el)
                node = next(el.iter(f"{{{SVG}}}text"), None)
                return txt, float(node.get("x", 0)) if node is not None else 0.0
    return None


def panel_size(root: ET.Element) -> tuple[float, float]:
    """Panel size in its own user units (the viewBox, else width/height)."""
    vb = root.get("viewBox")
    if vb:
        _, _, w, h = (float(v) for v in vb.replace(",", " ").split())
        return w, h
    num = lambda s: float(re.match(r"[\d.]+", s).group())  # noqa: E731
    return num(root.get("width")), num(root.get("height"))


def load_panel(path: Path, prefix: str) -> tuple[list[ET.Element], float, float]:
    text = path.read_text(encoding="utf-8")
    text = re.sub(r"<\?xml[^>]*\?>", "", text)
    text = re.sub(r"<!DOCTYPE[^>]*>", "", text)
    root = ET.fromstring(prefix_ids(text, prefix))
    w, h = panel_size(root)
    return list(root), w, h


def assemble(spec: dict, out: Path) -> dict:
    base = Path(spec["dir"])
    width = float(spec["width"])
    pad = float(spec.get("pad", 0))
    band = float(spec.get("band", 40))
    let = {"size": 28, "weight": "bold", "dx": 4, "dy": 30} | spec.get("letter", {})
    body: list[ET.Element] = []
    y = pad
    report = {"cells": []}
    for r, row in enumerate(spec["rows"]):
        crop_top, crop_bottom = float(row.get("crop_top", 0)), float(row.get("crop_bottom", 0))
        height = float(row["height"]) - crop_top - crop_bottom  # visible cell height
        for c, cell in enumerate(row["cells"]):
            x0 = pad + float(cell["x"])
            cw = float(cell.get("w", width / len(row["cells"])))
            moved_title = None
            ytx = None
            if "file" in cell:
                kids, pw, ph = load_panel(base / cell["file"], f"r{r}c{c}_")
                if cell.get("title_match"):
                    moved_title = pop_title(kids, cell["title_match"])
                ytx = re.search(r'class="ytitle"[^>]*?\sx="([\d.]+)"', (base / cell["file"]).read_text())
            else:  # letter only, for sub-panels that live inside another panel's file
                kids, pw, ph = [], 0.0, 0.0
            s = float(cell.get("scale", 1.0))
            sw, sh = pw * s, ph * s
            align = cell.get("align", "topleft")
            ox = {"topleft": 0.0, "top": (cw - sw) / 2, "center": (cw - sw) / 2}[align]
            trim = float(cell.get("trim_top", 0))  # blank at the top of the panel to ignore when centring
            oy = {"topleft": 0.0, "top": 0.0, "center": (height - (sh - trim * s)) / 2 - trim * s}[align] - crop_top
            if sw > cw + 0.5 or sh > height + 0.5:
                report.setdefault("overflow", []).append(
                    f'{cell["file"]}: {sw:.0f}x{sh:.0f} exceeds cell {cw:.0f}x{height:.0f}'
                )
            g = ET.Element(
                f"{{{SVG}}}g",
                {
                    "id": f'panel-{cell.get("label", r * 10 + c)}',
                    "transform": f"translate({x0 + ox:.2f},{y + band + oy:.2f}) scale({s})",
                },
            )
            if kids:
                report["boxes_split"] = report.get("boxes_split", 0) + split_plotly_box_fills(kids)
                g.extend(kids)
                # Clip to the cell so cropped whitespace cannot paint over a neighbour.
                cid = f"cellclip-r{r}c{c}"
                clip = ET.Element(f"{{{SVG}}}clipPath", {"id": cid})
                ET.SubElement(
                    clip,
                    f"{{{SVG}}}rect",
                    {"x": f"{x0:.2f}", "y": f"{y + band:.2f}", "width": f"{cw:.2f}", "height": f"{height:.2f}"},
                )
                body.append(clip)
                outer = ET.Element(f"{{{SVG}}}g", {"clip-path": f"url(#{cid})"})
                outer.append(g)
                body.append(outer)
            if moved_title:
                t = ET.Element(
                    f"{{{SVG}}}text",
                    {
                        "id": f'title-{cell.get("label", r * 10 + c)}',
                        "x": f"{x0 + ox + moved_title[1] * s:.2f}",  # centred over the panel's own axes
                        "y": f'{y + band + float(cell["title_y"]):.2f}',
                        "text-anchor": "middle",
                        "font-family": "Arial",
                        "font-size": str(cell.get("title_size", 20)),
                        "fill": "#000000",
                    },
                )
                t.text = moved_title[0]
                body.append(t)
            if cell.get("label"):
                t = ET.Element(
                    f"{{{SVG}}}text",
                    {
                        "id": f'letter-{cell["label"]}',
                        "x": f'{x0 + (ox + float(ytx.group(1)) - 13 if cell.get("letter_over_ylabel") and ytx else let["dx"]):.2f}',
                        "y": f'{y + let["dy"]:.2f}',
                        "font-family": "Arial",
                        "font-size": str(let["size"]),
                        "font-weight": let["weight"],
                        "fill": "#000000",
                    },
                )
                t.text = cell["label"]
                body.append(t)
            report["cells"].append((cell.get("file", "(letter only)"), round(pw, 1), round(ph, 1), s))
        y += band + height
    total_h = y + pad
    total_w = width + 2 * pad
    svg = ET.Element(
        f"{{{SVG}}}svg",
        {
            "width": f"{total_w:g}",
            "height": f"{total_h:g}",
            "viewBox": f"0 0 {total_w:g} {total_h:g}",
        },
    )
    bg = ET.SubElement(svg, f"{{{SVG}}}rect", {"width": f"{total_w:g}", "height": f"{total_h:g}", "fill": "#ffffff"})
    del bg
    svg.extend(body)
    ET.indent(svg)
    out.write_text('<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(svg, encoding="unicode"), encoding="utf-8")
    report["size"] = (total_w, total_h)
    return report


if __name__ == "__main__":
    spec = json.loads(Path(sys.argv[1]).read_text())
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path(spec["dir"]).parent / spec["out"]
    rep = assemble(spec, out)
    print(f"wrote {out}  ({rep['size'][0]:g} x {rep['size'][1]:g})")
    for f, w, h, s in rep["cells"]:
        print(f"  {f}: {w} x {h} at scale {s}")
    if rep.get("boxes_split"):
        print(f"  split {rep['boxes_split']} Plotly box fills from their outlines")
    for msg in rep.get("overflow", []):
        print("  OVERFLOW", msg)
