"""Figure-1A-style Calling Cards enrichment histograms for every TF, in the multi-panel type sizes.

Same figure as
    fig_cc_enrichment_hist.py <TF> --plain --ymax 0 --bin-width 0.2 --log-y --pow2-x --panel-sizes
(title 20, axis labels 18, tick labels 16) for every TF in the promoter set, written to
figures/cc_enrichment_loglog_panels/ (PDF, PNG and SVG per TF). The older one-size versions stay in
figures/cc_enrichment_loglog/ (made by fig_cc_enrichment_gallery.py).

Usage:
    uv run scripts/fig_cc_enrichment_panels.py [--promoters start_codon_500bp] [TF ...]
"""

import argparse

import polars as pl

from common import drop_blacklisted
from fig_cc_enrichment_hist import FIG_DIR, PROMOTER_SETS, main as plot_one

OUT_DIR = FIG_DIR / "cc_enrichment_loglog_panels"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("tfs", nargs="*", help="regulator symbols; default every TF in the data")
    ap.add_argument("--promoters", choices=PROMOTER_SETS, default="start_codon_500bp")
    a = ap.parse_args()
    df = drop_blacklisted(pl.read_parquet(PROMOTER_SETS[a.promoters]))
    tfs = a.tfs or sorted(df["regulator_symbol"].unique().to_list())
    for tf in tfs:
        plot_one(tf, a.promoters, ymax=0, plain=True, bin_width=0.2, log_y=True, pow2_x=True,
                 out_dir=OUT_DIR, verbose=False, panel_sizes=True)
    print(f"{len(tfs)} TFs -> {OUT_DIR}")
