"""One contact sheet with a thumbnail of every TF's Calling Cards enrichment histogram, labelled by TF
and grouped by shape class (smooth / shouldered / ragged tail; see cc_hist_shape.py).

Reads the PNGs from figures/cc_enrichment_loglog_panels/ (make them with fig_cc_enrichment_panels.py) and
results/cc_hist_shape.csv, and writes figures/cc_enrichment_contact_sheet.png. Groups run from the smoothest
to the raggedest; within a group TFs are alphabetical. 6 columns.

Usage:  uv run scripts/cc_hist_contact_sheet.py
"""

import polars as pl
from PIL import Image, ImageDraw, ImageFont

from common import ROOT

SRC = ROOT / "figures" / "cc_enrichment_loglog_panels"
OUT = ROOT / "figures" / "cc_enrichment_contact_sheet.png"
SHAPES = ROOT / "results" / "cc_hist_shape.csv"
ORDER = ["smooth", "shouldered", "ragged tail"]
BLURB = {
    "smooth": "no zero-height bins, no dip of 2-fold or more",
    "shouldered": "a dip of 2- to 4-fold with at least 10 genes on both sides",
    "ragged tail": "single hump; the tail breaks into isolated genes with zero-height bins",
}
COLS, THUMB_W, LABEL_H, PAD, HEAD_H = 6, 400, 34, 8, 64
BOLD = "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
REG = "/System/Library/Fonts/Supplemental/Arial.ttf"


def main() -> None:
    shape = dict(pl.read_csv(SHAPES).select("tf", "shape").iter_rows())
    groups = {s: sorted(tf for tf, v in shape.items() if v == s) for s in ORDER}
    first = Image.open(next(SRC.glob("*.png")))
    thumb_h = round(THUMB_W * first.height / first.width)
    cell_w, cell_h = THUMB_W + PAD, thumb_h + LABEL_H + PAD
    total_rows = sum(-(-len(v) // COLS) for v in groups.values())
    sheet = Image.new(
        "RGB", (COLS * cell_w + PAD, total_rows * cell_h + len(groups) * HEAD_H + PAD), "white"
    )
    draw = ImageDraw.Draw(sheet)
    bold, reg, head = (ImageFont.truetype(BOLD, 26), ImageFont.truetype(REG, 26), ImageFont.truetype(BOLD, 40))
    y0 = PAD
    for name, tfs in groups.items():
        draw.text((PAD, y0 + 6), f"{name.capitalize()} ({len(tfs)})", fill="black", font=head)
        draw.text((PAD + 330 + 12 * len(name), y0 + 18), BLURB[name], fill="black", font=reg)
        y0 += HEAD_H
        for i, tf in enumerate(tfs):
            x, y = PAD + (i % COLS) * cell_w, y0 + (i // COLS) * cell_h
            draw.text((x + 4, y), tf, fill="black", font=bold)
            png = SRC / f"cc_enrichment_hist_{tf}_start_codon_500bp_plain_bin0.2_logy_pow2x.png"
            sheet.paste(Image.open(png).convert("RGB").resize((THUMB_W, thumb_h), Image.LANCZOS), (x, y + LABEL_H))
        y0 += -(-len(tfs) // COLS) * cell_h
    sheet.save(OUT)
    print(f"{sum(map(len, groups.values()))} TFs in {len(groups)} groups -> {OUT} ({sheet.width} x {sheet.height})")


if __name__ == "__main__":
    main()
