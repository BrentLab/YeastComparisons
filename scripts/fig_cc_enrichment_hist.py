"""Histogram of per-gene log2 Calling Cards enrichment, recomputed from hop counts.

Uses per-promoter hop counts from the callingcards 2026_analysis_set config.
For regulator r and promoter g, with E = experimental hops, B = background hops,
and totals summed over all non-blacklisted promoters (TE = sum E, TB = sum B):

    enrichment = ((E + TE/1e4) / TE) / ((B + TB/1e4) / TB)

i.e. a pseudocount of one hop per 10,000 hops in each sample. With these
pseudocounts, E = B = 0 gives log2 enrichment exactly 0.

Hop counts are small integers, so genes sharing the same (E, B) pair pile up at
one value and make spikes. Bars are split into genes with <= LOW_HOPS hops in
either sample and the rest, and the largest spikes are labeled "E/B".

Usage:
    uv run scripts/download.py callingcards 2026_analysis_set
    uv run scripts/fig_cc_enrichment_hist.py GZF3
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import polars as pl

from common import drop_blacklisted

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data/callingcards/2026_analysis_set.parquet"
FIG_DIR = ROOT / "figures"

PSEUDO_PER_HOP = 1e-4  # pseudocount = 1 hop per 10,000 total hops
LOW_HOPS = 1  # "low count": at most this many experimental or background hops
BIN_WIDTH = 0.05
N_SPIKE_LABELS = 10

SERIES = {"other": "#2a78d6", "low": "#eb6834"}
TEXT = "#0b0b0b"
MUTED = "#52514e"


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


def main(regulator: str) -> None:
    df = drop_blacklisted(pl.read_parquet(DATA).filter(pl.col("regulator_symbol") == regulator))
    if df.is_empty():
        sys.exit(f"{regulator} not found in {DATA.name}")
    df = log2_enrichment(df)
    x = df["log2_enrichment"].to_numpy()
    low = df["low_count"].to_numpy()

    bins = np.arange(np.floor(x.min() / BIN_WIDTH), np.ceil(x.max() / BIN_WIDTH) + 1) * BIN_WIDTH
    fig, ax = plt.subplots(figsize=(7, 3.8), layout="constrained")
    counts, _, _ = ax.hist(
        [x[~low], x[low]], bins=bins, stacked=True, color=[SERIES["other"], SERIES["low"]],
        label=[f"≥{LOW_HOPS + 1} hops in both samples", f"≤{LOW_HOPS} experimental or background hop"],
    )
    bar_tops = counts[-1]

    top = spikes(df).head(N_SPIKE_LABELS)
    labels_by_bin: dict[int, list[str]] = {}
    for e, b, v in top.select("experiment_hops", "background_hops", "log2_enrichment").iter_rows():
        i = min(np.searchsorted(bins, v, side="right") - 1, len(bar_tops) - 1)
        labels_by_bin.setdefault(i, []).append(f"{e:.0f}/{b:.0f}")
    for i, labels in labels_by_bin.items():
        ax.annotate(", ".join(labels), (bins[i] + BIN_WIDTH / 2, bar_tops[i]), xytext=(0, 2),
                    textcoords="offset points", ha="center", va="bottom", rotation=90, fontsize=7, color=MUTED)

    ax.set_xlabel("log2 Calling Cards enrichment (recomputed from hops)", color=TEXT)
    ax.set_ylabel("Target genes", color=TEXT)
    ax.set_title(f"{regulator} Calling Cards enrichment per gene", color=TEXT, loc="left")
    ax.set_ylim(top=bar_tops.max() * 1.15)
    ax.legend(frameon=False, fontsize=8, loc="upper right",
              title="Spike labels: experimental/background hops", title_fontsize=7)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=MUTED)

    FIG_DIR.mkdir(exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"cc_enrichment_hist_{regulator}.{ext}", dpi=200)

    print(f"{len(df):,} genes; {low.sum():,} low-count ({low.mean():.0%})")
    print("Largest low-count spikes (E/B hops -> log2 enrichment, genes):")
    for e, b, n, v in top.select("experiment_hops", "background_hops", "genes", "log2_enrichment").iter_rows():
        print(f"  {e:>3.0f}/{b:<3.0f} {v:+.2f}  {n}")
    print(f"Saved figures/cc_enrichment_hist_{regulator}.pdf/.png")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "GZF3")
