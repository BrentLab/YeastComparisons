"""Histogram of per-gene log2 Calling Cards enrichment, recomputed from hop counts.

Uses per-promoter hop counts from a callingcards analysis-set config; the
promoter set is chosen with --promoters (default: start_codon_500bp).
For regulator r and promoter g, with E = experimental hops, B = background hops,
and totals summed over all non-blacklisted promoters (TE = sum E, TB = sum B):

    enrichment = ((E + TE/1e4) / TE) / ((B + TB/1e4) / TB)

i.e. a pseudocount of one hop per 10,000 hops in each sample. With these
pseudocounts, E = B = 0 gives log2 enrichment exactly 0.

Enrichment is computed over all promoters; the histogram then shows only genes
with >= MIN_HOPS experimental and >= MIN_HOPS background hops.

Hop counts are small integers, so genes sharing the same (E, B) pair pile up at
one value and make spikes. Bars are split into genes with <= LOW_HOPS hops in
either sample and the rest, and the largest spikes are labeled "E/B".

Usage:
    uv run scripts/download.py callingcards annotated_feature_reprocess_start_codon_500bp_analysis
    uv run scripts/fig_cc_enrichment_hist.py GZF3 [--promoters yiming]
"""

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator
import numpy as np
import polars as pl

from common import drop_blacklisted, fs

ROOT = Path(__file__).resolve().parent.parent
CC_DIR = ROOT / "data/callingcards"
PROMOTER_SETS = {
    "start_codon_500bp": CC_DIR / "annotated_feature_reprocess_start_codon_500bp_analysis.parquet",
    "yiming": CC_DIR / "2026_analysis_set.parquet",
    "mindel": CC_DIR / "annotated_feature_reprocess_mindel_analysis.parquet",
    "intergenic": CC_DIR / "annotated_feature_reprocess_intergenic_analysis.parquet",
}
FIG_DIR = ROOT / "figures"

PSEUDO_PER_HOP = 1e-4  # pseudocount = 1 hop per 10,000 total hops
MIN_HOPS = 1  # plot only genes with at least this many hops in each sample
LOW_HOPS = 1  # "low count": at most this many experimental or background hops
BIN_WIDTH = 0.05
N_SPIKE_LABELS = 10

SERIES = {"other": "#2a78d6", "low": "#eb6834"}
TEXT = "black"
MUTED = "black"


def log2_enrichment(df: pl.DataFrame) -> pl.DataFrame:
    total_e, total_b = df["experiment_hops"].sum(), df["background_hops"].sum()
    return df.with_columns(
        log2_enrichment=(
            ((pl.col("experiment_hops") + total_e * PSEUDO_PER_HOP) / total_e)
            / ((pl.col("background_hops") + total_b * PSEUDO_PER_HOP) / total_b)
        ).log(2),
        low_count=(pl.col("experiment_hops") <= LOW_HOPS) | (pl.col("background_hops") <= LOW_HOPS),
    )


def spikes(df: pl.DataFrame) -> pl.DataFrame:
    """Most common low-count (E, B) pairs: each puts all its genes at one value."""
    return (
        df.filter("low_count")
        .group_by("experiment_hops", "background_hops")
        .agg(genes=pl.len(), log2_enrichment=pl.col("log2_enrichment").first())
        .sort("genes", descending=True)
    )


LABEL_GAP_PT = 9  # minimum horizontal spacing between rotated spike labels


def label_spikes(fig, ax, bins, bar_tops, labels_by_bin: dict[int, list[str]]) -> None:
    """Label spike bars; crowded labels are pushed right, with a leader line to their bar.

    Bars cut off by the y-limit are labeled just above the top of the axes.
    """
    fig.canvas.draw()  # finalize layout so data -> points conversion is correct
    to_pt = 72 / fig.dpi
    y_top = ax.get_ylim()[1]
    prev_pt = -np.inf
    for i in sorted(labels_by_bin):
        x = (bins[i] + bins[i + 1]) / 2
        x_pt = ax.transData.transform((x, 0))[0] * to_pt
        label_pt = max(x_pt, prev_pt + LABEL_GAP_PT)
        prev_pt = label_pt
        shifted = label_pt - x_pt > 0.5
        ax.annotate(
            ", ".join(labels_by_bin[i]), (x, min(bar_tops[i], y_top)), annotation_clip=False,
            xytext=(label_pt - x_pt, 12 if shifted else 2), textcoords="offset points",
            ha="center", va="bottom", rotation=90, fontsize=fs(7), color=MUTED,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.5, shrinkA=0, shrinkB=1) if shifted else None,
        )


def main(regulator: str, promoters: str, ymax: float | None, plain: bool = False,
         bin_width: float = BIN_WIDTH, log_y: bool = False, pow2_x: bool = False,
         out_dir: Path = FIG_DIR, verbose: bool = True, panel_sizes: bool = False,
         panel_pt: tuple[float, float] | None = None) -> None:
    data = PROMOTER_SETS[promoters]
    df = drop_blacklisted(pl.read_parquet(data).filter(pl.col("regulator_symbol") == regulator))
    if df.is_empty():
        sys.exit(f"{regulator} not found in {data.name}")
    n_all = len(df)
    df = log2_enrichment(df).filter(
        (pl.col("experiment_hops") >= MIN_HOPS) & (pl.col("background_hops") >= MIN_HOPS)
    )
    x = df["log2_enrichment"].to_numpy()
    low = df["low_count"].to_numpy()

    bins = np.arange(np.floor(x.min() / bin_width), np.ceil(x.max() / bin_width) + 1) * bin_width
    if panel_pt:  # fixed-size panel (pt) with identical plot-area geometry for every TF
        pw, ph = panel_pt
        left, right, bottom, top = 98, 10, 66, 40  # pt of room for y labels, x labels, title
        fig = plt.figure(figsize=(pw / 72, ph / 72))
        ax = fig.add_axes([left / pw, bottom / ph, (pw - left - right) / pw, (ph - bottom - top) / ph])
    else:
        fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    if plain:
        bar_tops, _, _ = ax.hist(x, bins=bins, color=SERIES["other"])
    else:
        counts, _, _ = ax.hist(
            [x[~low], x[low]], bins=bins, stacked=True, color=[SERIES["other"], SERIES["low"]],
            label=[f"≥{LOW_HOPS + 1} hops in both samples", f"Only {LOW_HOPS} experimental or background hop"],
        )
        bar_tops = counts[-1]

    top = spikes(df).head(N_SPIKE_LABELS)
    labels_by_bin: dict[int, list[str]] = {}
    for e, b, v in top.select("experiment_hops", "background_hops", "log2_enrichment").iter_rows():
        i = min(np.searchsorted(bins, v, side="right") - 1, len(bar_tops) - 1)
        labels_by_bin.setdefault(i, []).append(f"{e:.0f}/{b:.0f}")

    if pow2_x:  # data stay in log2 units; ticks are labeled 2^n
        span = float(bins[-1] - bins[0])
        step = max(1, int(np.ceil(span / 6))) if panel_pt else 1  # keep 2^n labels from colliding
        ax.xaxis.set_major_locator(MultipleLocator(step))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"$2^{{{v:.0f}}}$"))
        ax.set_xlabel("Calling Cards enrichment", color=TEXT)
    else:
        ax.set_xlabel("log2 Calling Cards enrichment", color=TEXT)
    ax.set_ylabel("Number of promoters", color=TEXT)
    title = f"{regulator} Calling Cards enrichment per gene" + ("" if plain else f" ({promoters} promoters)")
    if panel_pt:
        ax.set_title(f"Calling Cards: {regulator}", color=TEXT, loc="center", pad=10)
    else:
        ax.set_title(title, color=TEXT, loc="left",
                     pad=36 if ymax and not plain else 6)
    if not plain:
        ax.text(0.99, 0.62, f"{len(df):,} of {n_all:,} genes with ≥{MIN_HOPS} hop in each sample",
                transform=ax.transAxes, ha="right", fontsize=fs(7), color=MUTED)
    if log_y:
        ax.set_yscale("log", base=2)
    ax.set_ylim(top=ymax or bar_tops.max() * (2 if log_y else 1.15))
    if ymax:
        n_cut = int((bar_tops > ymax).sum())
        ax.text(0.99, 0.55, f"y-axis cut at {ymax:g}; {n_cut} taller bars truncated",
                transform=ax.transAxes, ha="right", fontsize=fs(7), color=MUTED)
    if not plain:
        ax.legend(frameon=False, fontsize=fs(8), loc="upper right",
                  title="Spike labels: experimental/background hops", title_fontsize=fs(7))
        label_spikes(fig, ax, bins, bar_tops, labels_by_bin)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED)
    if panel_sizes:
        # Multi-panel figure type sizes (Figure 1): title 20, axis labels 18, tick labels 16.
        ax.title.set_fontsize(fs(10))
        ax.xaxis.label.set_fontsize(fs(9))
        ax.yaxis.label.set_fontsize(fs(9))
        ax.tick_params(labelsize=fs(8))

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"cc_enrichment_hist_{regulator}_{promoters}" + ("_plain" if plain else "")
    if bin_width != BIN_WIDTH:
        stem += f"_bin{bin_width:g}"
    if log_y:
        stem += "_logy"
    if pow2_x:
        stem += "_pow2x"
    if panel_pt:
        stem += f"_{panel_pt[0]:g}x{panel_pt[1]:g}"
    for ext in ("pdf", "png", "svg"):
        fig.savefig(out_dir / f"{stem}.{ext}", dpi=200)
    plt.close(fig)
    if not verbose:
        return

    print(f"{len(df):,} of {n_all:,} genes plotted; {low.sum():,} low-count ({low.mean():.0%})")
    print("Largest low-count spikes (E/B hops -> log2 enrichment, genes):")
    for e, b, n, v in top.select("experiment_hops", "background_hops", "genes", "log2_enrichment").iter_rows():
        print(f"  {e:>3.0f}/{b:<3.0f} {v:+.2f}  {n}")
    print(f"Saved {(out_dir / stem).relative_to(ROOT)}.pdf/.png/.svg")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("regulator", nargs="?", default="GZF3")
    parser.add_argument("--promoters", choices=PROMOTER_SETS, default="start_codon_500bp")
    parser.add_argument("--ymax", type=float, default=50, help="y-axis limit; 0 = fit tallest bar")
    parser.add_argument("--plain", action="store_true", help="single color, no spike labels or legend")
    parser.add_argument("--bin-width", type=float, default=BIN_WIDTH, help="histogram bin width (log2 units)")
    parser.add_argument("--log-y", action="store_true", help="log2-scale y axis")
    parser.add_argument("--pow2-x", action="store_true", help="label x ticks as 2^n (enrichment, not log2)")
    parser.add_argument("--panel-pt", type=float, nargs=2, metavar=("W", "H"),
                        help="fixed panel size in pt (e.g. 420 360): identical plot area, short centred title")
    parser.add_argument("--panel-sizes", action="store_true",
                        help="use the multi-panel type sizes: title 20, axis labels 18, ticks 16")
    args = parser.parse_args()
    main(args.regulator, args.promoters, args.ymax, args.plain, args.bin_width, args.log_y, args.pow2_x,
         panel_sizes=args.panel_sizes, panel_pt=tuple(args.panel_pt) if args.panel_pt else None)
