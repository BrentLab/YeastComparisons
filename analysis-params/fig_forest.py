"""Forest plots for the pooled processing-parameter models (run fit_params_models.py --pooled first).

One panel per effect. Rows: each perturbation dataset (estimates from the heterogeneity model,
which lets every dataset have its own processing effects; identical to the separate per-dataset
fits) and, below, the pooled shared-effect estimate (diamonds). Within a row, the five points
are top N = 10..100, light to dark. Bars: 95% CI, SEs clustered by TF. The panel subtitle gives
the range over top N of the heterogeneity p (do the datasets differ on this effect?).

Panels: for each factor with two remaining levels, the effect averaged over the other factors
and within each level of the other two-level factor; for promoter set (3+ levels), each set vs
the mean of the others.

Usage: uv run analysis-params/fig_forest.py [--round drop_intergenic_kang_mindel] [--criteria Relaxed]
       [--data v2|v1]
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
from common import fs  # noqa: E402  (importing common sets the 2x font size)
from fig_params import ALL_DATASETS, GRID, MUTED, PROMOTER_LABEL, TEXT  # noqa: E402

#: data version -> (results dir, figures dir); see fit_params_models.py --data
DIRS = {"v1": (HERE / "results" / "pooled", HERE / "figures" / "pooled"),
        "v2": (HERE / "results" / "v2" / "pooled", HERE / "figures" / "v2" / "pooled"),
        "v2matched": (HERE / "results" / "v2_matched" / "pooled",
                      HERE / "figures" / "v2_matched" / "pooled"),
        "v2h30matched": (HERE / "results" / "v2_h30_matched" / "pooled",
                         HERE / "figures" / "v2_h30_matched" / "pooled"),
        "v2h30dedupmatched": (HERE / "results" / "v2_h30_dedup_matched" / "pooled",
                             HERE / "figures" / "v2_h30_dedup_matched" / "pooled"),
        "v2matched_sum": (HERE / "results" / "v2_matched_sum" / "pooled",
                          HERE / "figures" / "v2_matched_sum" / "pooled")}
TOPN_COLOR = {10: "#6da7ec", 25: "#3987e5", 50: "#256abf", 75: "#184f95", 100: "#0d366b"}
OR_TICKS = [0.5, 0.67, 0.8, 0.9, 1, 1.1, 1.25, 1.5, 2, 2.5, 3]
LABEL = {"assay": "ChEC vs ChIP-exo", "method": "Promoter enrichment vs peak calling",
         "promoter_set": "Promoter set vs mean of others"}
LEVEL_LABEL = {"peak_calling": "peak calling", "promoter_enrichment": "promoter enrichment",
               "ChEC": "ChEC", "ChIP-exo": "ChIP-exo"}
SUB_STEP, GROUP_GAP = 0.16, 0.5  # vertical spacing between top-N points, and between rows


def panels(contr: pd.DataFrame) -> list[list[tuple[str, str]]]:
    """Rows of (contrast name, panel title), one row per factor with 2+ remaining levels."""
    cells = contr[contr.kind == "cell"]
    levels = {f: [v for v in cells[f].unique() if v] for f in ["assay", "method", "promoter_set"]}
    binary = [f for f in ["assay", "method"] if len(levels[f]) == 2]
    rows = []
    for f, (lv, vs) in [("assay", ("ChEC", "ChIP-exo")),
                        ("method", ("promoter_enrichment", "peak_calling"))]:
        if f not in binary:
            continue
        base = f"{f}: {lv} vs {vs}"
        row = [(base, f"{LABEL[f]}\naveraged")]
        for g in binary:
            if g != f:
                row += [(f"{base} | {v}", f"{LABEL[f]}\nwithin {LEVEL_LABEL[v]}") for v in levels[g]]
        rows.append(row)
    if len(levels["promoter_set"]) >= 3:
        rows.append([(f"promoter_set: {p} vs others", f"{PROMOTER_LABEL[p]} vs mean of\nthe other promoter sets")
                     for p in levels["promoter_set"]])
    return rows


def p_range(p: pd.Series) -> str:
    fmt = lambda v: "<0.001" if v < 0.001 else f"{v:.3f}"  # noqa: E731
    lo, hi = p.min(), p.max()
    return "dataset differences, p over top N: " + (fmt(lo) if fmt(lo) == fmt(hi) else f"{fmt(lo)}–{fmt(hi)}")


def main(round_: str, criteria: str, data: str) -> None:
    src, out = DIRS[data][0] / round_, DIRS[data][1] / round_
    out.mkdir(parents=True, exist_ok=True)
    pooled = pd.read_csv(src / "contrasts.csv").fillna({"assay": "", "method": "", "promoter_set": ""})
    by_ds = pd.read_csv(src / "contrasts_by_dataset.csv")
    pooled, by_ds = pooled[pooled.criteria == criteria], by_ds[by_ds.criteria == criteria]
    datasets = {db: lab for db, lab in ALL_DATASETS.items() if db in set(by_ds.dataset)}
    layout = panels(pooled)
    tops = sorted(pooled.top_n.unique())
    groups = list(datasets) + ["pooled"]
    # y position: groups top to bottom, top N 10..100 top to bottom within a group
    y0 = {g: -(i * (len(tops) * SUB_STEP + GROUP_GAP)) for i, g in enumerate(groups)}
    y0["pooled"] -= GROUP_GAP / 2
    ypos = {(g, n): y0[g] - k * SUB_STEP for g in groups for k, n in enumerate(tops)}

    ncols = max(len(r) for r in layout)
    height = 1.0 + len(groups) * len(tops) * 0.3
    fig, axes = plt.subplots(len(layout), ncols, figsize=(8.5 * ncols + 2, height * len(layout) + 1.5),
                             squeeze=False, layout="constrained")
    for r, row in enumerate(layout):
        names = [n for n, _ in row]
        used = pd.concat([pooled[pooled.contrast.isin(names)], by_ds[by_ds.contrast.isin(names)]])
        lo = min(0.8, np.exp(used.ci_lo.min()) / 1.03)
        hi = max(1.25, np.exp(used.ci_hi.max()) * 1.03)
        for j in range(ncols):
            ax = axes[r, j]
            if j >= len(row):
                ax.set_visible(False)
                continue
            name, title = row[j]
            for g in groups:
                src_df = pooled if g == "pooled" else by_ds[by_ds.dataset == g]
                d = src_df[src_df.contrast == name].set_index("top_n")
                for n in tops:
                    e = d.loc[n]
                    y, col = ypos[(g, n)], TOPN_COLOR[n]
                    ax.plot([np.exp(e.ci_lo), np.exp(e.ci_hi)], [y, y], color=col, lw=2.5,
                            solid_capstyle="butt", zorder=2)
                    ax.plot(np.exp(e.log_or), y, marker="D" if g == "pooled" else "o",
                            ms=11 if g == "pooled" else 8, color=col, mec="white", mew=1, zorder=3)
            ax.axvline(1, color="#ff0000", lw=2, alpha=1, zorder=1.8)
            sep = (y0[groups[-2]] - (len(tops) - 1) * SUB_STEP + y0["pooled"]) / 2
            ax.axhline(sep, color=GRID, lw=1.5, zorder=0)
            ax.set_xscale("log")
            ax.set_xlim(lo, hi)
            ax.xaxis.set_major_locator(FixedLocator([t for t in OR_TICKS if lo <= t <= hi]))
            ax.xaxis.set_minor_locator(NullLocator())
            ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}")
            ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
            centers = [y0[g] - (len(tops) - 1) * SUB_STEP / 2 for g in groups]
            ax.set_yticks(centers, [datasets.get(g, "Pooled\n(shared effect)") for g in groups]
                          if j == 0 else [""] * len(groups))
            ax.tick_params(axis="y", length=0)
            ax.tick_params(colors=MUTED)
            ax.set_ylim(min(ypos.values()) - SUB_STEP * 2, max(ypos.values()) + SUB_STEP * 2)
            for side in ("top", "right", "left"):
                ax.spines[side].set_visible(False)
            ax.spines["bottom"].set_color(MUTED)
            p_het = pooled[pooled.contrast == name].p_het
            ax.set_title(f"{title}\n{p_range(p_het)}", color=TEXT, loc="left", fontsize=fs(10))
            ax.set_xlabel("Odds ratio (log scale)", color=TEXT)
    handles = [Line2D([], [], color=c, marker="o", ms=8, lw=2.5, label=f"top {n}") for n, c in TOPN_COLOR.items()]
    handles.append(Line2D([], [], color=MUTED, marker="D", ms=11, lw=0, label="pooled"))
    fig.legend(handles=handles, loc="outside lower center", ncols=len(handles), frameon=False)
    missing = [lab.split(" (")[0] for db, lab in ALL_DATASETS.items() if db not in datasets]
    note = f"; {', '.join(missing)} omitted (identical to Relaxed)" if missing else ""
    title_round = ("all options" if round_ == "all" else
                   "without " + ", ".join(PROMOTER_LABEL.get(x, x) for x in round_[5:].split("_")))
    if data == "v2matched":
        title_round += "; matched list lengths"
    fig.suptitle("Processing effects on responsiveness odds by perturbation dataset and pooled",
                 color=TEXT, fontsize=fs(12))
    stem = f"forest_{criteria}"
    for ext in ("png", "svg"):
        fig.savefig(out / f"{stem}.{ext}", dpi=150)
    print(f"Saved {out.relative_to(HERE.parent)}/{stem}.png/.svg")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", default="drop_intergenic_kang_mindel")
    ap.add_argument("--criteria", default="Relaxed", choices=["Relaxed", "Stringent"])
    ap.add_argument("--data", default="v2h30matched", choices=list(DIRS))
    a = ap.parse_args()
    plt.rcParams["svg.fonttype"] = "none"  # keep SVG text editable
    main(a.round, a.criteria, a.data)
