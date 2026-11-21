"""Shared helpers for all analyses."""

from pathlib import Path

import matplotlib.pyplot as plt
import polars as pl

# Figure text style for all figures: every font size is FONT_SCALE x matplotlib's default.
# Relative sizes (title, axis labels, tick labels, legend) scale with font.size;
# explicit sizes in scripts go through fs().
FONT_SCALE = 2
plt.rcParams["font.size"] = 10 * FONT_SCALE
# SVGs keep text as editable <text> elements (not glyph outlines).
plt.rcParams["svg.fonttype"] = "none"
# All figure text in Arial (also the font named in SVGs, so it opens as Arial when edited).
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial"]
# Math text (e.g. 2^n tick labels) in Arial too, instead of matplotlib's DejaVu math font.
plt.rcParams.update({"mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.sf": "Arial",
                     "mathtext.it": "Arial:italic", "mathtext.bf": "Arial:bold"})
# One type size per figure: titles, axis labels, tick labels and legends all use font.size.
plt.rcParams.update({key: "medium" for key in (
    "axes.titlesize", "axes.labelsize", "xtick.labelsize", "ytick.labelsize", "legend.fontsize",
    "legend.title_fontsize", "figure.titlesize", "figure.labelsize")})

def fs(size: float) -> float:
    """Scale an explicit font size by FONT_SCALE."""
    return size * FONT_SCALE

ROOT = Path(__file__).resolve().parent.parent
BLACKLIST = ROOT / "blacklist.csv"


def blacklisted_loci() -> list[str]:
    return pl.read_csv(BLACKLIST)["locus_tag"].to_list()


def drop_blacklisted(df: pl.DataFrame) -> pl.DataFrame:
    """Remove blacklisted genes as targets (and as regulators, where present).

    Apply immediately after loading any dataset, before computing totals,
    normalizations, or ranks.
    """
    loci = blacklisted_loci()
    for col in ("target_locus_tag", "regulator_locus_tag"):
        if col in df.columns:
            df = df.filter(~pl.col(col).is_in(loci))
    return df
