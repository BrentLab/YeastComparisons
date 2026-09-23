"""Shared helpers for all analyses."""

from pathlib import Path

import polars as pl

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
