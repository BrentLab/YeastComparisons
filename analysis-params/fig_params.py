"""Figures for one fit of the processing-parameter models (all options, or with some levels removed) (run fit_params_models.py first).

Figure 1 (cells_top<N>_<criteria>): one panel per perturbation dataset. Odds ratio of a top-N
    bound gene being responsive, for each remaining assay x method x promoter-set cell, relative
    to the reference cell (first remaining level of each factor). Color = method, line style +
    marker = assay.
Figure 2 (effects_by_topn_<criteria>): how the effects change with top N. Rows (for factors with
    2+ remaining levels): ChEC vs ChIP-exo within each method; promoter enrichment vs peak
    calling within each promoter set (within each assay once one promoter set is left); each
    promoter set vs the mean of the others.
Error bars / bands: 95% CI, SEs clustered by regulator. Log-scale y; 1 = no effect.

Usage: uv run analysis-params/fig_params.py [--round all|drop_intergenic_kang_mindel] [--top-n 25] [--criteria Relaxed]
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

#: data version -> (results dir, figures dir); see fit_params_models.py --data
DIRS = {"v1": (HERE / "results", HERE / "figures"),
        "v2": (HERE / "results" / "v2", HERE / "figures" / "v2"),
        "v2matched": (HERE / "results" / "v2_matched", HERE / "figures" / "v2_matched"),
        "v2h30matched": (HERE / "results" / "v2_h30_matched", HERE / "figures" / "v2_h30_matched")}

ALL_DATASETS = {
    "hackett": "Hackett (induction)",
    "degron": "Mahendrawada (degron)",
    "kemmeren": "Kemmeren (deletion)",
    "hu_reimand": "Hu/Reimand (deletion)",
}


def datasets_in(c):
    """Datasets with results for this criterion, in display order."""
    return {db: lab for db, lab in ALL_DATASETS.items() if db in set(c.perturbation_db)}


def omitted_note(c):
    gone = [lab.split(" (")[0] for db, lab in ALL_DATASETS.items() if db not in set(c.perturbation_db)]
    return f"; {', '.join(gone)} omitted (identical to Relaxed)" if gone else ""
PROMOTERS = ["intergenic", "kang", "mindel", "500bp"]
#: Paper names for the promoter definitions (data ids on the left). kang: intergenic truncated
#: at 700 bp (Kang et al.); mindel: at least 700 bp, extended to the next upstream feature
#: (Barkai lab); 500bp: exactly 500 bp upstream of the start codon.
PROMOTER_LABEL = {"intergenic": "intergenic", "kang": "700-truncated", "mindel": "700-extended",
                  "500bp": "500"}
METHODS = ["peak_calling", "promoter_enrichment"]
METHOD_COLOR = {"peak_calling": "#2a78d6", "promoter_enrichment": "#eb6834"}
METHOD_LABEL = {"peak_calling": "Peak calling", "promoter_enrichment": "Promoter enrichment"}
ASSAY_STYLE = {"ChEC": dict(ls="-", marker="o"), "ChIP-exo": dict(ls="--", marker="s")}
# Fixed per promoter set (color follows the entity across fits); distinct markers because
# kang/500bp sit in the CVD warning band.
PROMOTER_STYLE = {"intergenic": dict(color="#4a3aa7", marker="s"),
                  "kang": dict(color="#1baf7a", marker="o"),
                  "mindel": dict(color="#eda100", marker="^"),
                  "500bp": dict(color="#e87ba4", marker="D")}
TEXT, MUTED, GRID, INK = "#0b0b0b", "#52514e", "#d9d8d3", "#3b3a37"
OR_TICKS = [0.5, 0.67, 0.8, 1, 1.25, 1.5, 2, 2.5, 3]


def style_axis(ax, ymin, ymax):
    ax.set_yscale("log")
    ax.set_ylim(ymin, ymax)
    ax.yaxis.set_major_locator(FixedLocator([t for t in OR_TICKS if ymin <= t <= ymax]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:g}")
    ax.axhline(1, color=MUTED, lw=1, zorder=0)
    ax.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    ax.tick_params(colors=MUTED)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)


def y_limits(lo, hi):
    return min(0.8, np.exp(np.nanmin(lo)) / 1.05), max(1.25, np.exp(np.nanmax(hi)) * 1.05)


def levels_in(contr):
    cells = contr[contr.kind == "cell"]
    return ([a for a in ["ChIP-exo", "ChEC"] if a in set(cells.assay)],
            [m for m in METHODS if m in set(cells.method)],
            [p for p in PROMOTERS if p in set(cells.promoter_set)])


def fig_cells(contr, models, top_n, criteria, title_round):
    assays, methods, proms = levels_in(contr)
    c = contr[(contr.kind == "cell") & (contr.top_n == top_n) & (contr.criteria == criteria)]
    m = models[(models.top_n == top_n) & (models.criteria == criteria)].set_index("perturbation_db")
    ymin, ymax = y_limits(c.ci_lo, c.ci_hi)
    datasets = datasets_in(c)
    ncols = 2 if len(datasets) == 4 else len(datasets)
    nrows = -(-len(datasets) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(9 * ncols, 7.5 * nrows + 0.5), sharey=True,
                             layout="constrained", squeeze=False)
    series = [(mt, a) for mt in methods for a in assays]
    offsets = dict(zip(series, np.linspace(-0.15, 0.15, len(series)) if len(series) > 1 else [0]))
    x0 = np.arange(len(proms))
    for ax, (db, label) in zip(axes.flat, datasets.items()):
        d = c[c.perturbation_db == db]
        for (method, assay), dx in offsets.items():
            s = d[(d.method == method) & (d.assay == assay)].set_index("promoter_set").loc[proms]
            st, col = ASSAY_STYLE[assay], METHOD_COLOR[method]
            ax.errorbar(x0 + dx, np.exp(s.log_or), capsize=0, lw=2, ls=st["ls"], color=col,
                        yerr=[np.exp(s.log_or) - np.exp(s.ci_lo), np.exp(s.ci_hi) - np.exp(s.log_or)],
                        marker=st["marker"], ms=10, mfc=col if assay == "ChEC" else "white",
                        mec=col, mew=2, zorder=3)
        style_axis(ax, ymin, ymax)
        ax.set_xticks(x0, [PROMOTER_LABEL[p] for p in proms])
        ax.set_xlim(-0.5, len(proms) - 0.5)
        ax.set_title(f"{label}\n{m.loc[db, 'n_regulators']} TFs", color=TEXT, loc="left",
                     fontsize=fs(11))
    ref = f"{assays[0]},\n{METHOD_LABEL[methods[0]].lower()}, {PROMOTER_LABEL[proms[0]]}"
    for ax in axes[:, 0]:
        ax.set_ylabel(f"Odds ratio vs {ref}", color=TEXT)
    for ax in axes[-1]:
        ax.set_xlabel("Promoter set", color=TEXT)
    handles = [Line2D([], [], color=METHOD_COLOR[k], lw=2, label=METHOD_LABEL[k]) for k in methods]
    handles += [Line2D([], [], color=INK, lw=2, ls=ASSAY_STYLE[a]["ls"], marker=ASSAY_STYLE[a]["marker"],
                       ms=10, mfc=INK if a == "ChEC" else "white", mec=INK, mew=2, label=a)
                for a in ["ChEC", "ChIP-exo"] if a in assays]
    fig.legend(handles=handles, loc="outside lower center", ncols=len(handles), frameon=False)
    fig.suptitle(f"Responsiveness of top-{top_n} bound genes by processing choice\n"
                 f"({criteria} response criterion; {title_round}{omitted_note(c)})",
                 color=TEXT, fontsize=fs(12))
    return fig, f"cells_top{top_n}_{criteria}"


def fig_by_topn(contr, criteria, title_round):
    assays, methods, proms = levels_in(contr)
    c = contr[contr.criteria == criteria]
    rows = []  # (y label, {series key: contrast name}, encoding)
    if len(assays) == 2:
        rows.append(("ChEC vs ChIP-exo",
                     {mt: f"assay: ChEC vs ChIP-exo | {mt}" for mt in methods}
                     if len(methods) > 1 else {methods[0]: "assay: ChEC vs ChIP-exo"}, "method"))
    if len(methods) == 2:
        if len(proms) > 1:
            rows.append(("Promoter enrichment\nvs peak calling",
                         {p: f"method: promoter_enrichment vs peak_calling | {p}" for p in proms},
                         "promoter"))
        else:  # one promoter set left: split by assay instead (assay x method interaction)
            rows.append(("Promoter enrichment\nvs peak calling",
                         {a: f"method: promoter_enrichment vs peak_calling | {a}" for a in assays}
                         if len(assays) > 1 else {"": "method: promoter_enrichment vs peak_calling"},
                         "assay"))
    if len(proms) >= 3:
        rows.append(("Promoter set vs\nmean of the others",
                     {p: f"promoter_set: {p} vs others" for p in proms}, "promoter"))
    elif len(proms) == 2:
        rows.append((f"{PROMOTER_LABEL[proms[1]]} vs {PROMOTER_LABEL[proms[0]]}",
                     {proms[1]: f"promoter_set: {proms[1]} vs {proms[0]}"}, "promoter"))
    used = c[c.contrast.isin([n for _, d, _ in rows for n in d.values()])]
    ymin, ymax = y_limits(used.ci_lo, used.ci_hi)
    tops = sorted(c.top_n.unique())
    datasets = datasets_in(c)
    fig, axes = plt.subplots(len(rows), len(datasets), figsize=(5.5 * len(datasets) + 9, 5.7 * len(rows) + 1.5),
                             sharex=True, sharey=True, layout="constrained", squeeze=False)
    for r, (row_label, series, enc) in enumerate(rows):
        for j, (db, label) in enumerate(datasets.items()):
            ax = axes[r, j]
            for key, name in series.items():
                s = c[(c.perturbation_db == db) & (c.contrast == name)].set_index("top_n").loc[tops]
                ls, mfc = "-", None
                if enc == "method":
                    col, mk = METHOD_COLOR[key], "o"
                elif enc == "assay":
                    st = ASSAY_STYLE.get(key, ASSAY_STYLE["ChEC"])
                    col, mk, ls = INK, st["marker"], st["ls"]
                    mfc = "white" if key == "ChIP-exo" else INK
                else:
                    col, mk = PROMOTER_STYLE[key]["color"], PROMOTER_STYLE[key]["marker"]
                ax.fill_between(tops, np.exp(s.ci_lo), np.exp(s.ci_hi), color=col, alpha=0.12, lw=0)
                ax.plot(tops, np.exp(s.log_or), lw=2, ls=ls, color=col, marker=mk, ms=9,
                        mfc=mfc or col, mec=col, mew=2)
            style_axis(ax, ymin, ymax)
            ax.set_xticks(tops)
            if r == 0:
                ax.set_title(label, color=TEXT, loc="left", fontsize=fs(10))
            if r == len(rows) - 1:
                ax.set_xlabel("Top N bound genes", color=TEXT)
            if j == 0:
                ax.set_ylabel(row_label, color=TEXT)
        if enc == "method":
            handles = [Line2D([], [], color=METHOD_COLOR[k], lw=2, marker="o", ms=9,
                              label=f"within {METHOD_LABEL[k].lower()}") for k in series]
        elif enc == "assay":
            handles = [Line2D([], [], color=INK, lw=2, ls=ASSAY_STYLE[k]["ls"],
                              marker=ASSAY_STYLE[k]["marker"], ms=9, mew=2, mec=INK,
                              mfc="white" if k == "ChIP-exo" else INK, label=f"within {k}")
                       for k in series if k]
        else:
            handles = [Line2D([], [], color=PROMOTER_STYLE[k]["color"], lw=2,
                              marker=PROMOTER_STYLE[k]["marker"], ms=9,
                              label=(f"within {PROMOTER_LABEL[k]}" if "|" in name else PROMOTER_LABEL[k]))
                       for k, name in series.items()]
        axes[r, -1].legend(handles=handles, loc="upper left", bbox_to_anchor=(1.02, 1),
                           frameon=False, fontsize=fs(9))
    fig.suptitle(f"Effect of each processing choice on responsiveness odds, by top N\n"
                 f"({criteria} response criterion; {title_round}; 95% CI{omitted_note(c)})",
                 color=TEXT, fontsize=fs(12))
    return fig, f"effects_by_topn_{criteria}"


def main(round_: str, top_n: int, criteria: str, data: str) -> None:
    src, out = DIRS[data][0] / round_, DIRS[data][1] / round_
    out.mkdir(parents=True, exist_ok=True)
    contr = pd.read_csv(src / "contrasts.csv")
    contr[["assay", "method", "promoter_set"]] = contr[["assay", "method", "promoter_set"]].fillna("")
    models = pd.read_csv(src / "models.csv")
    title_round = ("all options" if round_ == "all" else
                   "without " + ", ".join(PROMOTER_LABEL.get(x, x) for x in round_[5:].split("_")))
    if data == "v2matched":
        title_round += "; matched list lengths"
    for fig, stem in [fig_cells(contr, models, top_n, criteria, title_round),
                      fig_by_topn(contr, criteria, title_round)]:
        for ext in ("png", "svg"):
            fig.savefig(out / f"{stem}.{ext}", dpi=150)
        print(f"Saved {out.relative_to(HERE.parent)}/{stem}.png/.svg")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", default="all", help="results subdirectory, e.g. all or drop_intergenic_kang_mindel")
    ap.add_argument("--top-n", type=int, default=25)
    ap.add_argument("--criteria", default="Relaxed", choices=["Relaxed", "Stringent"])
    ap.add_argument("--data", default="v2h30matched", choices=list(DIRS))
    a = ap.parse_args()
    plt.rcParams["svg.fonttype"] = "none"  # keep SVG text editable
    main(a.round, a.top_n, a.criteria, a.data)
