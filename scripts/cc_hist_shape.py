"""Shape metrics of each TF's Calling Cards log2-enrichment histogram (the Figure 1A histograms).

For every TF, take the same histogram as fig_cc_enrichment_hist.py (bin 0.2 log2 units, genes with at
least MIN_HOPS hops in both samples) and measure how far it departs from "a smooth decline with no gap
and no substantial local minimum" (the GAT4 shape, Fig 1A):

  mode_x          log2 enrichment of the tallest bin
  right_gaps      zero-height bins between the mode and the last non-empty bin (the 'tail')
  first_gap_x     log2 enrichment where the first right-hand zero bin appears (the dense part of the tail ends)
  right_stranded  genes sitting beyond the first right-hand zero bin (isolated high-enrichment genes)
  left_gaps       zero-height bins between the first non-empty bin and the mode
  dip_depth       depth of the deepest interior local minimum whose SMALLER flank still holds >= 10 genes:
                  log2((flank + 1) / (valley + 1)); flank = tallest bar on that side. 0 = no such minimum.
                  A dip in a sparse tail cannot score because the flank there is < 10 genes by construction.
  dip_at          log2 enrichment of that dip
  tail_dip        the same measure with no flank minimum (counts the noisy sparse tail too)
  shape           smooth (no gap, dip < 1) / ragged tail (gaps only in the sparse tail) /
                  shouldered (dip 1-2) / two-peaked (dip >= 2)

Usage:  uv run scripts/cc_hist_shape.py  ->  results/cc_hist_shape.csv
"""

import numpy as np
import polars as pl

from common import ROOT, drop_blacklisted
from fig_cc_enrichment_hist import MIN_HOPS, PROMOTER_SETS, log2_enrichment

BIN = 0.2
MIN_FLANK = 10


def hist_for(df: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    x = log2_enrichment(df).filter(
        (pl.col("experiment_hops") >= MIN_HOPS) & (pl.col("background_hops") >= MIN_HOPS)
    )["log2_enrichment"].to_numpy()
    bins = np.arange(np.floor(x.min() / BIN), np.ceil(x.max() / BIN) + 1) * BIN
    return np.histogram(x, bins)


def deepest_dip(counts: np.ndarray, edges: np.ndarray, min_flank: int) -> tuple[float, float]:
    best = (0.0, float("nan"))
    left_max = np.maximum.accumulate(counts)
    right_max = np.maximum.accumulate(counts[::-1])[::-1]
    for i in range(1, len(counts) - 1):
        flank = min(left_max[i - 1], right_max[i + 1])
        if flank >= min_flank and counts[i] < flank:
            depth = float(np.log2((flank + 1) / (counts[i] + 1)))
            if depth > best[0]:
                best = (depth, float((edges[i] + edges[i + 1]) / 2))
    return best


def shape_of(counts: np.ndarray, edges: np.ndarray) -> dict:
    nz = np.nonzero(counts)[0]
    mode = int(np.argmax(counts))
    zeros = counts == 0
    right = [i for i in range(mode, nz[-1] + 1) if zeros[i]]
    left = [i for i in range(nz[0], mode) if zeros[i]]
    stranded = int(counts[right[0]:].sum()) if right else 0
    depth, at = deepest_dip(counts, edges, MIN_FLANK)
    tail_depth, _ = deepest_dip(counts, edges, 1)
    if depth >= 2:
        label = "two-peaked"
    elif depth >= 1:
        label = "shouldered"
    elif right or left:
        label = "ragged tail"
    else:
        label = "smooth"
    return dict(
        genes=int(counts.sum()), mode_x=round(float((edges[mode] + edges[mode + 1]) / 2), 2),
        last_x=round(float(edges[nz[-1] + 1]), 1), right_gaps=len(right), first_gap_x=round(float((edges[right[0]] + edges[right[0] + 1]) / 2), 2) if right else None,
        right_stranded=stranded,
        left_gaps=len(left), dip_depth=round(depth, 2), dip_at=round(at, 2) if depth else None,
        tail_dip=round(tail_depth, 2), shape=label,
    )


def main() -> None:
    df = drop_blacklisted(pl.read_parquet(PROMOTER_SETS["start_codon_500bp"]))
    rows = [dict(tf=tf, **shape_of(*hist_for(g))) for (tf,), g in df.group_by("regulator_symbol")]
    out = pl.DataFrame(rows).sort(["dip_depth", "right_gaps"], descending=True)
    (ROOT / "results").mkdir(exist_ok=True)
    out.write_csv(ROOT / "results" / "cc_hist_shape.csv")
    pl.Config.set_tbl_rows(60)
    pl.Config.set_tbl_cols(12)
    print(out.group_by("shape").len().sort("len", descending=True))
    print(out.select(
        pl.col("right_gaps").median().alias("med_right_gaps"), pl.col("right_stranded").median().alias("med_stranded"),
        pl.col("right_stranded").quantile(0.9).alias("p90_stranded"), pl.col("dip_depth").max().alias("max_dip"),
    ))
    print(out.head(14))
    print(out.filter(pl.col("shape") == "smooth"))


if __name__ == "__main__":
    main()
