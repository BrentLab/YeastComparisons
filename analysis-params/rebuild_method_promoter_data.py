"""Rebuild the method x promoter-set panel with Kemmeren-style Stringent criteria everywhere.

Follows sections 1-3 of Chase's notebook (tfbpshiny/tmp/topn_method_regression.ipynb), calling
the app's own functions in tfbpshiny.materialize, with two deliberate differences:

1. Stringent responsiveness for Hackett, Hu/Reimand and degron is redefined to match Kemmeren's
   published criterion (Kemmeren et al. 2014: fold change > 1.7, FDR-adjusted p < 0.05; the app
   encodes it as |log2 effect| > 0.77):
     hackett     |log2_shrunken_timecourses| > 0.77   (no p-value column, so effect only)
     hu_reimand  |effect| > 0.77 and pval < 0.05      (pval is FDR-adjusted, Reimand 2010)
     degron      |log2FoldChange| > 0.77 and padj < 0.05   (app default: > 0.38, padj < 0.1)
   Kemmeren's effect column is switched from Madj (slow-growth signature removed) to M, the
   log2(mutant/WT) that its pval tests: no p-values exist for Madj, and Kemmeren et al. 2014
   applied the criterion to M. So Kemmeren Stringent is |M| > 0.77 and pval < 0.05, the
   published criterion.
   Relaxed is unchanged (p < 0.05 where there is a p-value; effect > 0 otherwise).
   The app's presets and column map are overridden in this process only; its code is not changed.
2. No full-overlap floor (REQUIRE_FULL_OVERLAP = False): short top-N lists are kept, since
   our binomial models weight each list by its own n.

Only the four perturbation datasets used in the analysis are built (the Chua et al. 2006
knockout and overexpression datasets, ids hughes_knockout / hughes_overexpression, are excluded).

Also writes, per perturbation dataset and criterion, the fraction of TF-gene pairs called
responsive, over the default samples (e.g. Hackett at 45 min), for all regulators in the
dataset and for the regulators in the analysis (measured in both binding assays).

Run with tfbpshiny's environment (it needs the app's package and labretriever); data come from
HuggingFace using the stored HuggingFace login:

    cd /Users/brent/D/Projects/tfbpshiny && .venv/bin/python \
        /Users/brent/D/Projects/YeastComparisons/analysis-params/rebuild_method_promoter_data.py

Outputs (analysis-params/):
    method_promoter_lm_data_v2.csv                  the panel (same columns as before)
    results/responsive_fraction_by_criterion.csv    fraction of TF-gene pairs responsive
"""

from __future__ import annotations

import logging
import os

os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
import sys
import time
from pathlib import Path

import duckdb
import pandas as pd

#: tfbpshiny source tree whose code builds the data. v2 was built with commit d92a745 (2026-10-07);
#: point TFBPSHINY_SRC at a checkout/archive of that commit to reproduce it exactly
#: (e.g. `git -C tfbpshiny archive d92a745 | tar -x -C <dir>`). Run with tfbpshiny's .venv python.
#: Default: the pinned copy at data/tfbpshiny_d92a745_dedup if present, else the live checkout. That copy is tfbpshiny at
#: d92a745 plus pinned_app_dedup.patch (one row per sample/regulator/target in the perturbation stage); build it with
#:   git -C tfbpshiny archive d92a745 | tar -x -C data/tfbpshiny_d92a745_dedup && patch -p1 -d data/tfbpshiny_d92a745_dedup < analysis-params/pinned_app_dedup.patch
_PINNED = Path(__file__).resolve().parent.parent / "data" / "tfbpshiny_d92a745_dedup"
TFBPSHINY = Path(os.environ.get("TFBPSHINY_SRC",
                                _PINNED if _PINNED.exists() else "/Users/brent/D/Projects/tfbpshiny"))
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(TFBPSHINY))

from labretriever import VirtualDB  # noqa: E402

from tfbpshiny.materialize.comparison.method_promoter_model import (  # noqa: E402
    ASSAY_PRIMARIES,
    _allowed_sample_ids,
    _regulator_intersection,
    build_method_promoter_panel,
    method_promoter_model_schema_sql,
    method_promoter_model_target_universe_schema_sql,
    method_promoter_model_topn_schema_sql,
    resolve_panel_cells,
)
from tfbpshiny.materialize.comparison.topn import (  # noqa: E402
    BINDING_TOPN_CONFIGS,
    PERTURBATION_DATASET_COLUMNS,
    perturbation_stage_sql,
)
from tfbpshiny.materialize.coordinating.sql import (  # noqa: E402
    binding_methods_sql,
    dataset_registry_sql,
    promoter_sets_sql,
)
from tfbpshiny.materialize.coordinator import (  # noqa: E402
    _exec_static,
    _method_promoter_topn_staged,
    _vdb_to_table,
)
from tfbpshiny.materialize.metadata.sql import meta_select_sql  # noqa: E402
from tfbpshiny.materialize.rounding import DEFAULT_FLOAT_DECIMALS  # noqa: E402
from tfbpshiny.utils.vdb_init import DEFAULT_DATASET_FILTERS, DEFAULT_RESPONSIVENESS_PRESETS  # noqa: E402

#: Hackett time point (minutes). Default 30 (chosen 2026-11-13, matching the app since 2026-10-09:
#: one sample per regulator, 196 regulators, and closer to direct effects). The original v2 used 45
#: (tfbpshiny d92a745's default); HACKETT_TIME=45 rebuilds that. Non-45 outputs get the suffix
#: _h<time> (so the default files are *_v2_h30*), and the 45-minute files keep their old names.
HACKETT_TIME = float(os.environ.get("HACKETT_TIME", "30"))
SUFFIX = ("" if HACKETT_TIME == 45 else f"_h{HACKETT_TIME:g}") + os.environ.get("OUT_TAG", "")  # OUT_TAG=_dedup: separate files
DEFAULT_DATASET_FILTERS["hackett"]["time"]["value"] = [HACKETT_TIME]  # mutated in place, as below

#: Ranking of the promoter-enrichment datasets (Rossi and Mahendrawada ChEC-seq annotated-feature configs, i.e. every
#: dataset with a rank_col of enrichment in the pinned app). Default pvalue (2026-11-30): rank by the
#: Poisson p-value of the promoter's signal, as -log_poisson_pval (the log column is computed in log space and is
#: finite for every row, so it keeps full resolution where the linear p-value underflows). ENRICHMENT_RANKING=score
#: gives the earlier ranking by the raw enrichment score (outputs then get the suffix _enrscore). Peak-calling datasets,
#: Calling Cards and Harbison are untouched. The dict is mutated in place, so build_matched_length.py (which imports this
#: module) sees the same ranking.
ENRICHMENT_RANKING = os.environ.get("ENRICHMENT_RANKING", "pvalue")
assert ENRICHMENT_RANKING in ("pvalue", "score"), ENRICHMENT_RANKING
PROMOTER_ENRICHMENT_DBS = ("chec_m2025", "chec_m2025_mindel", "chec_m2025_500bp", "chec_m2025_intergenic",
                           "rossi", "rossi_mindel", "rossi_500bp", "rossi_intergenic")
for _db in PROMOTER_ENRICHMENT_DBS:
    if ENRICHMENT_RANKING == "pvalue":
        BINDING_TOPN_CONFIGS[_db].update(rank_col="log_poisson_pval", rank_asc=True)
    else:
        BINDING_TOPN_CONFIGS[_db].update(rank_col="enrichment", rank_asc=False)
if ENRICHMENT_RANKING == "score":
    SUFFIX += "_enrscore"

CONFIG_PATH = TFBPSHINY / "tfbpshiny" / "brentlab_yeast_collection.yaml"
OUTPUT_CSV = HERE / f"method_promoter_lm_data_v2{SUFFIX}.csv"
FRACTION_CSV = HERE / "results" / f"responsive_fraction_by_criterion{SUFFIX}.csv"
PERTURBATION_DBS = ["degron", "hackett", "hu_reimand", "kemmeren"]
TOP_N_VALUES = (10, 25, 50, 75, 100)
PRESETS = ("Relaxed", "Stringent")
CHUNK = 200

#: Kemmeren et al. 2014's criterion, as the app encodes it for Kemmeren: |log2 FC| > 0.77
#: (log2 1.7 = 0.766) and FDR-adjusted p < 0.05.
KEMMEREN_STRINGENT = (0.77, 0.05)
# Mutated in place: the app's planner reads this dict at call time.
DEFAULT_RESPONSIVENESS_PRESETS["Stringent"]["hackett"] = KEMMEREN_STRINGENT
DEFAULT_RESPONSIVENESS_PRESETS["Stringent"]["hu_reimand"] = KEMMEREN_STRINGENT
DEFAULT_RESPONSIVENESS_PRESETS["Stringent"]["degron"] = KEMMEREN_STRINGENT
# Kemmeren: threshold M (what pval tests), not Madj. Mutated in place: the coordinator imports
# this same dict (as TOPN_PERTURBATION_COLUMNS) and perturbation_stage_sql reads it at call time.
PERTURBATION_DATASET_COLUMNS["kemmeren"] = ("M", "pval")

logging.basicConfig(level=logging.WARNING)
logging.getLogger("labretriever").setLevel(logging.ERROR)


def thresholds(preset: str, p_db: str) -> tuple[float, float]:
    p = DEFAULT_RESPONSIVENESS_PRESETS[preset]
    return p.get(p_db, p["*"])


def responsive_fractions(vdb, conn, registry_df) -> pd.DataFrame:
    """Fraction of TF-gene pairs responsive, per dataset x criterion, default samples."""
    rows = []
    for p_db in PERTURBATION_DBS:
        sql, params = perturbation_stage_sql(p_db)
        d = vdb._conn.execute(sql, params).df()
        allowed = _allowed_sample_ids(conn, registry_df, p_db)
        if allowed is not None:
            d = d[d.perturbation_sample_id.isin({str(s) for s in allowed})]
        analysis_regs = _regulator_intersection(conn, p_db)
        has_p = bool(PERTURBATION_DATASET_COLUMNS[p_db][1])
        for preset in PRESETS:
            e, p = thresholds(preset, p_db)
            resp = d.effect.abs() > e
            if has_p:
                resp &= d.pvalue < p
            for regs, label in [(None, "all regulators"), (analysis_regs, "analysis regulators")]:
                m = d.regulator_locus_tag.isin(regs) if regs is not None else slice(None)
                rows.append(dict(
                    perturbation_db=p_db, criteria=preset, regulators=label,
                    effect_threshold=e, pvalue_threshold=p if has_p else None,
                    n_samples=d[m].perturbation_sample_id.nunique(),
                    n_regulators=d[m].regulator_locus_tag.nunique(),
                    n_pairs=int(resp[m].size), n_responsive=int(resp[m].sum()),
                    frac_responsive=float(resp[m].mean())))
    return pd.DataFrame(rows)


def main() -> None:
    t0 = time.monotonic()
    vdb = VirtualDB(str(CONFIG_PATH), token=os.getenv("HF_TOKEN"), local_files_only=False)
    conn = duckdb.connect(":memory:")
    for sql, label in ((promoter_sets_sql(), "promoter_sets"),
                       (binding_methods_sql(), "binding_methods"),
                       (dataset_registry_sql(), "dataset_registry")):
        _exec_static(conn, sql, label)
    registry_df = conn.execute(
        "SELECT db_name, hf_repo, hf_config, primary_db_name, promoter_set_id,"
        " binding_method_id FROM dataset_registry").df()
    cells_map = resolve_panel_cells(registry_df)
    needed = sorted(set(cells_map.values()) | set(ASSAY_PRIMARIES) | set(PERTURBATION_DBS))
    for db in needed:
        _vdb_to_table(vdb, conn, meta_select_sql(db), {}, f"{db}_meta", db, mode="create")
    for sql, label in ((method_promoter_model_schema_sql(), "mpm"),
                       (method_promoter_model_topn_schema_sql(), "mpm_topn"),
                       (method_promoter_model_target_universe_schema_sql(), "mpm_universe")):
        _exec_static(conn, sql, label)
    print(f"setup {time.monotonic() - t0:.0f}s; tfbpshiny from {TFBPSHINY}; Hackett at {HACKETT_TIME:g} min")
    print("Stringent thresholds in use:")
    for p_db in PERTURBATION_DBS:
        print(f"  {p_db:11s} effect/p columns {PERTURBATION_DATASET_COLUMNS[p_db]}  Relaxed {thresholds('Relaxed', p_db)}  Stringent {thresholds('Stringent', p_db)}")

    fr = responsive_fractions(vdb, conn, registry_df)
    FRACTION_CSV.parent.mkdir(exist_ok=True)
    fr.to_csv(FRACTION_CSV, index=False)
    pd.set_option("display.width", 200)
    print("\nfraction of TF-gene pairs responsive (default samples):")
    print(fr.round(4).to_string(index=False))

    t0 = time.monotonic()
    n_units = _method_promoter_topn_staged(vdb, conn, registry_df, PERTURBATION_DBS,
                                           list(TOP_N_VALUES), list(PRESETS), CHUNK,
                                           DEFAULT_FLOAT_DECIMALS)
    print(f"\nstaged {n_units} query units in {time.monotonic() - t0:.0f}s")

    panels = []
    for p_db in PERTURBATION_DBS:
        for top_n in TOP_N_VALUES:
            for preset in PRESETS:
                panel = build_method_promoter_panel(conn, registry_df, p_db, top_n,
                                                    DEFAULT_RESPONSIVENESS_PRESETS[preset])
                if panel.empty:
                    print(f"  (empty panel) {p_db} top_n={top_n} {preset}")
                    continue
                panel.insert(0, "criteria", preset)
                panel.insert(0, "top_n", top_n)
                panel.insert(0, "perturbation_db", p_db)
                panels.append(panel)
    out = pd.concat(panels, ignore_index=True)
    out.to_csv(OUTPUT_CSV, index=False)
    print(f"wrote {OUTPUT_CSV} ({len(out):,} rows, "
          f"{out.groupby(['perturbation_db', 'top_n', 'criteria']).ngroups} panels)")


if __name__ == "__main__":
    main()
