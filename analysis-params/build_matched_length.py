"""Matched-length version of the method x promoter-set panel.

Peak-calling top-N lists are often shorter than N (tied pairs dropped at the cutoff, or too few
peaks), and promoter-enrichment lists almost never are. Responsive rate falls with binding rank,
so a shorter list has a slightly higher rate. To compare the methods on equal footing, this
script truncates each promoter-enrichment list to exactly the length of the matching
peak-calling list (same TF, assay, promoter set, perturbation dataset and top N).

How lists are built (re-implementing, gene by gene, what the app's SQL does in
tfbpshiny.materialize.comparison.topn.topn_pair_select_sql_v2, so the unmatched lists reproduce
method_promoter_lm_data_v2.csv exactly; this is checked):
  * binding rows: binding_stage_sql (common candidate pool; a peak-calling NULL score -> 0),
    restricted to the app's default binding samples;
  * candidates for a TF: targets the perturbation dataset measured for that TF, excluding the TF
    itself; ranked by score (descending) within the binding sample;
  * a gene is in the top N if its tie group's average rank <= N;
  * n = list genes scored by the TF's default perturbation sample; responsive as in the
    Stringent/Relaxed presets set by rebuild_method_promoter_data.py (imported, so the same
    overrides apply: common Stringent rule, Kemmeren on M).

Matching: for each pair, m = n of the peak-calling list. The promoter-enrichment list becomes its
top m genes by rank; if the m-th slot falls inside a tie group, each gene of that group gets
weight (slots left) / (group size) -- the expected count under random tie-breaking -- so n = m
exactly and n_responsive may be fractional. Peak-calling lists are unchanged.

Run with tfbpshiny's environment:
    cd /Users/brent/D/Projects/tfbpshiny && .venv/bin/python \
        /Users/brent/D/Projects/YeastComparisons/analysis-params/build_matched_length.py

--peak-score sum ranks peak-calling genes by the sum of their peak scores instead of the maximum
(scores from compute_peak_sums.py, which reproduces the published maxima exactly).

Output: analysis-params/method_promoter_lm_data_v2_matched.csv (same columns as v2), or
method_promoter_lm_data_v2_matched_sum.csv with --peak-score sum.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import argparse

import duckdb
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rebuild_method_promoter_data as rb  # noqa: E402  (applies the threshold/column overrides)

from tfbpshiny.materialize.comparison.method_promoter_model import (  # noqa: E402
    ASSAY_PRIMARIES,
    _allowed_sample_ids,
    _regulator_intersection,
    promoter_set_target_universe,
    resolve_panel_cells,
)
from tfbpshiny.materialize.comparison.topn import (  # noqa: E402
    BINDING_TOPN_CONFIGS,
    PERTURBATION_DATASET_COLUMNS,
    binding_stage_sql,
    perturbation_stage_sql,
)

OUT = {"max": HERE / f"method_promoter_lm_data_v2{rb.SUFFIX}_matched.csv",
       "sum": HERE / f"method_promoter_lm_data_v2{rb.SUFFIX}_matched_sum.csv"}
V2 = HERE / f"method_promoter_lm_data_v2{rb.SUFFIX}.csv"  # HACKETT_TIME env var, see rebuild script
#: Per-promoter peak scores recomputed from the peak files (compute_peak_sums.py).
PEAK_SCORES = HERE / "results" / "peak_scores"
ASSAY_LABEL = {"rossi_500bp": "ChIP-exo", "chec_m2025_500bp": "ChEC"}


def use_summed_scores(b: pd.DataFrame, assay: str, pset: str) -> pd.DataFrame:
    """Replace each peak-calling gene's score (max peak score; 0 = no peak) by the sum of its peak
    scores. Checks first that the staged score equals the recomputed max for every gene."""
    s = duckdb.sql(f"SELECT * FROM '{PEAK_SCORES / f'{ASSAY_LABEL[assay]}_{pset}.parquet'}'").df()
    s = s.assign(binding_sample_id=s.sample_id.astype(str))
    j = b.merge(s[["binding_sample_id", "target_locus_tag", "max_score", "sum_score"]],
                on=["binding_sample_id", "target_locus_tag"], how="left")
    assert len(j) == len(b)
    assert np.allclose(j.score, j.max_score.fillna(0.0)), f"{assay} {pset}: staged score != recomputed max"
    return j.assign(score=j.sum_score.fillna(0.0)).drop(columns=["max_score", "sum_score"])
MAX_RANK = 400  # keep genes whose first rank is within this; ample for N <= 100 plus ties


def setup():
    vdb = rb.VirtualDB(str(rb.CONFIG_PATH), token=os.getenv("HF_TOKEN"), local_files_only=False)
    conn = duckdb.connect(":memory:")
    for sql, label in ((rb.promoter_sets_sql(), "promoter_sets"),
                       (rb.binding_methods_sql(), "binding_methods"),
                       (rb.dataset_registry_sql(), "dataset_registry")):
        rb._exec_static(conn, sql, label)
    registry_df = conn.execute(
        "SELECT db_name, hf_repo, hf_config, primary_db_name, promoter_set_id,"
        " binding_method_id FROM dataset_registry").df()
    cells = resolve_panel_cells(registry_df)
    for db in sorted(set(cells.values()) | set(ASSAY_PRIMARIES) | set(rb.PERTURBATION_DBS)):
        rb._vdb_to_table(vdb, conn, rb.meta_select_sql(db), {}, f"{db}_meta", db, mode="create")
    return vdb, conn, registry_df, cells


def ranked_genes(vdb, conn, registry_df, b_db, universe, regs) -> pd.DataFrame:
    """Binding rows for default samples of `regs`: sample, regulator, target, score."""
    cfg = BINDING_TOPN_CONFIGS[b_db]
    sql, params = binding_stage_sql(binding_view=b_db, binding_sample_col=cfg["binding_sample_col"],
                                    rank_col=cfg["rank_col"], target_blacklist=cfg.get("target_blacklist", ()),
                                    binding_dedup_cte=cfg.get("binding_dedup_cte", ""),
                                    target_universe=universe, no_signal_value=cfg.get("no_signal_value"))
    b = vdb._conn.execute(sql, params).df()
    ids = _allowed_sample_ids(conn, registry_df, b_db)
    if ids is not None:
        b = b[b.binding_sample_id.isin({str(i) for i in ids})]
    b = b[b.regulator_locus_tag.isin(regs) & (b.regulator_locus_tag != b.target_locus_tag)]
    b = b.rename(columns={"rank_value": "score"})
    if cfg["rank_asc"]:  # p-value style ranking (smaller = better): the matching code ranks a descending score
        b = b.assign(score=-b.score.astype(float))
    return b


def rank_within(b: pd.DataFrame) -> pd.DataFrame:
    """Add first rank, tie-group size and average rank per binding sample (score descending)."""
    g = b.groupby("binding_sample_id").score
    b = b.assign(first=g.rank(method="min", ascending=False),
                 avg=g.rank(method="average", ascending=False))
    return b[b["first"] <= MAX_RANK]


def score_lists(top: pd.DataFrame, resp: pd.DataFrame, weight: str | None = None) -> pd.DataFrame:
    """n and n_responsive per regulator x criteria (optionally weighted genes)."""
    j = top.merge(resp, on=["regulator_locus_tag", "target_locus_tag"])
    w = j[weight] if weight else 1.0
    j = j.assign(w=w, wr=w * j.responsive)
    return (j.groupby(["regulator_locus_tag", "criteria"], as_index=False)
             .agg(n=("w", "sum"), n_responsive=("wr", "sum")))


def matched_top(ranked: pd.DataFrame, m: pd.Series) -> pd.DataFrame:
    """Top m genes per regulator, splitting the boundary tie group fractionally."""
    r = ranked.merge(m.rename("m").reset_index(), on="regulator_locus_tag")
    last = r["first"] + r.groupby(["binding_sample_id", "score"]).score.transform("size") - 1
    inside = last <= r.m                       # whole tie group within the first m slots
    straddle = (r["first"] <= r.m) & ~inside   # group crossing slot m
    size = last - r["first"] + 1
    r["weight"] = np.where(inside, 1.0, np.where(straddle, (r.m - r["first"] + 1) / size, 0.0))
    return r[r.weight > 0]


def main(peak_score: str = "max") -> None:
    t0 = time.monotonic()
    vdb, conn, registry_df, cells = setup()
    universes = {a: promoter_set_target_universe(vdb, registry_df, a) for a in ASSAY_PRIMARIES}
    rows = []
    for p_db in rb.PERTURBATION_DBS:
        regs = _regulator_intersection(conn, p_db)
        sql, params = perturbation_stage_sql(p_db)
        pert = vdb._conn.execute(sql, params).df()
        measured = pert[["regulator_locus_tag", "target_locus_tag"]].drop_duplicates()
        ids = _allowed_sample_ids(conn, registry_df, p_db)
        pd_def = pert if ids is None else pert[pert.perturbation_sample_id.isin({str(i) for i in ids})]
        has_p = bool(PERTURBATION_DATASET_COLUMNS[p_db][1])
        resp = []
        for preset in rb.PRESETS:
            e, pv = rb.thresholds(preset, p_db)
            ok = pd_def.effect.abs() > e
            if has_p:
                ok &= pd_def.pvalue <= pv
            resp.append(pd_def[["regulator_locus_tag", "target_locus_tag"]].assign(criteria=preset, responsive=ok.astype(float)))
        resp = pd.concat(resp)
        for (assay, pset, method), b_db in cells.items():
            if method != "peak_calling":
                continue
            b_pk = ranked_genes(vdb, conn, registry_df, b_db, universes[assay], regs)
            if peak_score == "sum":
                b_pk = use_summed_scores(b_pk, assay, pset)
            b_pk = rank_within(b_pk.merge(measured, on=["regulator_locus_tag", "target_locus_tag"]))
            b_pe = rank_within(ranked_genes(vdb, conn, registry_df, cells[(assay, pset, "promoter_enrichment")],
                                            universes[assay], regs)
                               .merge(measured, on=["regulator_locus_tag", "target_locus_tag"]))
            for top_n in rb.TOP_N_VALUES:
                pk = score_lists(b_pk[b_pk.avg <= top_n], resp)
                pe_full = score_lists(b_pe[b_pe.avg <= top_n], resp)
                m = pk[pk.criteria == rb.PRESETS[0]].set_index("regulator_locus_tag").n
                pe_m = score_lists(matched_top(b_pe, m), resp, weight="weight")
                for method_, df, kind in [("peak_calling", pk, "matched"), ("promoter_enrichment", pe_m, "matched"),
                                          ("peak_calling", pk, "check"), ("promoter_enrichment", pe_full, "check")]:
                    rows.append(df.assign(perturbation_db=p_db, top_n=top_n, method=method_, promoter_set=pset,
                                          assay=assay, kind=kind))
        print(f"{p_db} done ({time.monotonic() - t0:.0f}s)", flush=True)
    d = pd.concat(rows, ignore_index=True)

    # Check: unmatched lists must reproduce v2 exactly (n and n_responsive).
    key = ["perturbation_db", "top_n", "criteria", "regulator_locus_tag", "method", "promoter_set", "assay"]
    v2 = pd.read_csv(V2)
    chk = d[d.kind == "check"].merge(v2[key + ["n", "n_responsive"]], on=key, how="outer",
                                     suffixes=("_mine", "_v2"), indicator=True)
    both = chk[chk._merge == "both"]
    same = (both.n_mine == both.n_v2) & (both.n_responsive_mine == both.n_responsive_v2)
    print(f"reproduction of v2 ({'expected' if peak_score == 'max' else 'not expected: peak-calling lists re-ranked'}): "
          f"{chk._merge.value_counts().to_dict()}; identical n and n_responsive: "
          f"{same.mean():.4f} of {len(both):,} matched rows")

    # Matched panel: keep only TF x assay x promoter set pairs present (paired) in v2.
    mt = d[d.kind == "matched"].drop(columns="kind")
    mt = mt.merge(v2[key].drop_duplicates(), on=key)
    pair = ["perturbation_db", "top_n", "criteria", "regulator_locus_tag", "assay", "promoter_set"]
    mt = mt[mt.groupby(pair).method.transform("nunique") == 2]
    mt["responsive_ratio"] = mt.n_responsive / mt.n
    mt["n_non_responsive"] = mt.n - mt.n_responsive
    mt["n_intersecting_targets"] = np.nan
    mt = mt[[c for c in v2.columns]]
    mt.to_csv(OUT[peak_score], index=False)
    print(f"wrote {OUT[peak_score]} ({len(mt):,} rows; v2 has {len(v2):,}) in {time.monotonic() - t0:.0f}s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--peak-score", choices=["max", "sum"], default="max",
                    help="score ranking peak-calling genes: max peak score (published) or sum of peak "
                         "scores (from compute_peak_sums.py)")
    main(ap.parse_args().peak_score)
