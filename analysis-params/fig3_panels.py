"""Figure 3 panels in the multi-panel type sizes (title 20, axis labels 18, tick labels 16), 17.5 in wide.

A: promoter definition vs 500 bp (all four definitions, pooled model "all")
B: promoter enrichment vs peak calling (500 bp only; averaged over assays and within each assay)
C: ChEC-seq vs ChIP-exo (500 bp, promoter enrichment ranked by Poisson p-value; pooled and per perturbation dataset)

Same data and drawing as fig_promoter_decision.py / fig_method_decision.py / fig_assay_decision.py, with the
choices made for assembling the figure: one title per panel; the Relaxed/Stringent column headings only on
panel A (the columns line up down the page); the top-N legend under every panel (so each panel stands alone). Panels are drawn
at the final page width in points (17.5 in = 1260 pt), so type sizes in the assembled figure equal the sizes here.

Usage: uv run analysis-params/fig3_panels.py [--data v2h30dedupmatched]
Output: analysis-params/figures/<data dir>/fig3_panels/Fig3{A,B,C}_*.svg (and .png)
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, NullLocator

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
sys.path.insert(0, str(HERE))
from common import fs  # noqa: E402  (2x font size, Arial, editable SVG text)
from fig_forest import DIRS, TOPN_COLOR  # noqa: E402
from fig_params import GRID, MUTED, PROMOTER_LABEL  # noqa: E402
PROMOTER_LABEL = {**PROMOTER_LABEL, "kang": "700bp Truncated", "mindel": "700bp Extended"}  # app names (fig_params keeps the short ones)

TITLE, LABEL, TICK = fs(10), fs(9), fs(8)  # 20, 18, 16
CI_LW, MARK_MS, RED_LW = 3.2, 10.5, 2.5
SUB_STEP, GROUP_GAP, GAP_PT = 0.17, 0.55, 8
WIDTH_IN = 17.5  # 1260 pt: the width of the assembled figure
ASSAYS = ["intergenic", "kang", "mindel"]  # each compared with 500 bp (panel A)
ROW_LABEL = {"degron": "2025 degron", "hackett": "2020 ZEV", "kemmeren": "2014 TFKO", "hu_reimand": "2007 TFKO"}
BASE = "method: promoter_enrichment vs peak_calling"
ASSAY_METHOD = "promoter_enrichment"  # method for panel C. Promoter enrichment (ranked by -log Poisson p) is at least as good as peak calling (panel B)


def forest(spec: dict, out: Path) -> None:
    """One two-column (Relaxed | Stringent) forest plot: groups of five top-N rows each."""
    groups, tops = spec["groups"], sorted(TOPN_COLOR)
    y0 = [-i * (len(tops) * SUB_STEP + GROUP_GAP) for i in range(len(groups))]
    lo = min(g["lo"].min() for g in groups)
    hi = max(g["hi"].max() for g in groups)
    xmin, xmax = min(spec["xmin"], lo / 1.02), max(spec["xmax"], hi * 1.02)
    # Fixed geometry (pt) so the plot areas of the three panels line up column for column.
    W, H = WIDTH_IN * 72, spec["height"] * 72
    left, gap, right = 140, 60, 12
    top = 30 + (34 if spec["col_titles"] else 0)
    LEGEND_Y, LEGEND_GAP = 14, 8  # pt: space under the legend, and between the x-axis label and the legend
    bottom = 72 + (LEGEND_Y + LEGEND_GAP if spec["legend"] else 0)
    aw, ah = (W - left - gap - right) / 2, H - top - bottom
    fig = plt.figure(figsize=(WIDTH_IN, spec["height"]))
    ax_l = fig.add_axes([left / W, bottom / H, aw / W, ah / H])
    ax_r = fig.add_axes([(left + aw + gap) / W, bottom / H, aw / W, ah / H], sharey=ax_l)
    ax_r.tick_params(axis="y", labelleft=False)
    for ax, crit in zip((ax_l, ax_r), ["Relaxed", "Stringent"]):
        for i, g in enumerate(groups):
            d = g["df"][g["df"].criteria == crit].set_index("top_n")
            for k, n in enumerate(tops):
                e, y, col = d.loc[n], y0[i] - k * SUB_STEP, TOPN_COLOR[n]
                ax.plot([e.lo, e.hi], [y, y], color=col, lw=CI_LW, solid_capstyle="butt", zorder=2)
                ax.plot(e.est, y, "o", ms=MARK_MS, color=col, mec="white", mew=1.2, zorder=3)
        ax.axvline(1, color="#ff0000", lw=RED_LW, zorder=1.8)
        if spec["log"]:
            ax.set_xscale("log")
        ax.set_xlim(xmin, xmax)
        ax.xaxis.set_major_locator(FixedLocator([t for t in spec["ticks"] if xmin <= t <= xmax / 1.01]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}")
        ax.grid(axis="x", color=GRID, lw=1.0, zorder=0.5)
        ax.set_yticks([y - (len(tops) - 1) * SUB_STEP / 2 for y in y0], [g["label"] for g in groups])
        ax.set_ylim(y0[-1] - (len(tops) - 1) * SUB_STEP - 0.75, SUB_STEP * 1.5)  # room for the direction labels
        ax.tick_params(axis="y", length=0, labelsize=TICK, labelleft=ax is ax_l)
        ax.tick_params(axis="x", labelsize=TICK, colors=MUTED, labelcolor="black")
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(MUTED)
        ax.spines["bottom"].set_linewidth(1.6)
        ax.set_xlabel(spec["xlabel"], color="black", fontsize=LABEL)
        if spec["col_titles"]:
            ax.text(1, 1.02, f"{crit} response criterion", transform=ax.get_xaxis_transform(), ha="center",
                    va="bottom", color="black", fontsize=TITLE)
        for txt, sign, ha in ((spec["better"], 1, "left"), (spec["worse"], -1, "right")):
            ax.annotate(txt, xy=(1, 0.01), xycoords=ax.get_xaxis_transform(), xytext=(sign * GAP_PT, 0),
                        textcoords="offset points", ha=ha, va="bottom", color="#ff0000", fontsize=LABEL, zorder=5)
    fig.text(0.5, 1 - 14 / H, spec["title"], ha="center", va="center", color="black", fontsize=TITLE)
    if spec["legend"]:
        handles = [Line2D([], [], color=col, marker="o", ms=MARK_MS, lw=CI_LW, mec="white", mew=1.2, label=f"top {n}")
                   for n, col in TOPN_COLOR.items()]
        fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, LEGEND_Y / H), ncols=len(handles),
                   frameon=False, fontsize=TICK)
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("svg", "png"):
        fig.savefig(out / f"{spec['stem']}.{ext}", dpi=150)
    plt.close(fig)
    print(f"Saved {(out / spec['stem']).relative_to(HERE.parent)}.svg/.png")


def odds(df: pd.DataFrame, flip: bool = False) -> pd.DataFrame:
    """Contrast rows -> odds-ratio estimate and CI (flip: 'X vs Y' read as 'Y vs X')."""
    s = -1 if flip else 1
    out = df.copy()
    out["est"] = np.exp(s * df.log_or)
    out["lo"], out["hi"] = (np.exp(-df.ci_hi), np.exp(-df.ci_lo)) if flip else (np.exp(df.ci_lo), np.exp(df.ci_hi))
    return out


def group(label: str, df: pd.DataFrame, flip: bool = False) -> dict:
    d = odds(df, flip)
    return dict(label=label, df=d, lo=d.lo, hi=d.hi)


def main(data: str) -> None:
    root, figdir = DIRS[data]
    out = figdir.parent / "fig3_panels"
    all_c = pd.read_csv(root / "all" / "contrasts.csv")
    c500 = pd.read_csv(root / "drop_intergenic_kang_mindel" / "contrasts.csv")
    by_ds = pd.read_csv(root / "drop_intergenic_kang_mindel" / "contrasts_by_dataset.csv")

    forest(dict(
        stem="Fig3A_promoter_decision", height=6.50, title="Promoter definition vs 500 bp", col_titles=True, legend=True,
        groups=[group(PROMOTER_LABEL[a], all_c[all_c.contrast == f"promoter_set: 500bp vs {a}"], flip=True)
                for a in ASSAYS],
        log=False, ticks=[0.8, 0.85, 0.9, 0.95, 1, 1.05, 1.1], xmin=0.85, xmax=1.12, xlabel="Odds ratio vs 500 bp",
        worse="← worse than 500 bp", better="better than 500 bp →"), out)

    rows = [(f"{BASE}", "averaged over\nboth assays"), (f"{BASE} | ChEC", "within ChEC"),
            (f"{BASE} | ChIP-exo", "within ChIP-exo")]
    forest(dict(
        stem="Fig3B_method_decision", height=5.70, title="Promoter enrichment vs peak calling (500 bp)",
        col_titles=False, legend=True,
        groups=[group(lab, c500[c500.contrast == name]) for name, lab in rows],
        log=False, ticks=[0.8, 0.9, 1, 1.1, 1.2], xmin=0.85, xmax=1.24, xlabel="Odds ratio",
        worse="← peak calling better", better="enrichment better →"), out)

    contrast = f"assay: ChEC vs ChIP-exo | {ASSAY_METHOD}"
    pooled = c500[c500.contrast == contrast]
    ds = by_ds[by_ds.contrast == contrast]
    gs = [group("Pooled", pooled)] + [group(ROW_LABEL[db], ds[ds.dataset == db]) for db in ROW_LABEL
                                       if db in set(ds.dataset)]
    forest(dict(
        stem="Fig3C_assay_decision", height=7.80, title="ChEC-seq vs ChIP-exo (500 bp, promoter enrichment)",
        col_titles=False, legend=True, groups=gs,
        log=True, ticks=[0.6, 0.8, 1, 1.5, 2, 3], xmin=0.55, xmax=3.6, xlabel="Odds ratio (log scale)",
        worse="← ChIP-exo better", better="ChEC better →"), out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="v2h30dedupmatched", choices=list(DIRS))
    main(ap.parse_args().data)
