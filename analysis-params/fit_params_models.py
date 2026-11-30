"""Binomial (logit) models of binding-processing parameters vs perturbation-response agreement,
with optional removal of processing options (levels) before fitting.

Input: Chase's method_promoter_lm_data.csv. One row per (perturbation_db, top_n, criteria,
regulator, method, promoter_set, assay[, replicate sample]): n_responsive of the TF's
top-n bound genes (n, ties included) respond to its perturbation.

Data (--data):
  v2 (default)  method_promoter_lm_data_v2.csv, built by rebuild_method_promoter_data.py from the
                app's current code: one default sample per TF, no full-overlap floor, and a common
                Stringent rule in every perturbation dataset (|log2 FC| > 0.77, FDR/padj < 0.05;
                Hackett has no p-value; Kemmeren thresholds M). Outputs go to results/v2/.
  v1            Chase's original method_promoter_lm_data.csv. Outputs go to results/ as before.
                Hu/Reimand's Stringent rows are identical to its Relaxed rows there, so only
                Relaxed is kept.
The Chua et al. 2006 knockout and overexpression datasets (ids hughes_knockout,
hughes_overexpression; HF repo hughes_2006) are excluded (too few TFs, and under the old
Stringent criterion only 5-17 have any responsive genes); v2 does not contain them.

Steps
1. Average replicate samples. Some regulators have several samples per condition with no
   sample ID (e.g. YEL009C/GCN4 has 14 ChEC samples); averaging gives every regulator equal
   weight. responsive_ratio and n are averaged; the binomial weight is the mean n.
2. Drop the levels named with --drop (e.g. intergenic), then for each (perturbation_db,
   top_n, criteria) slice fit a binomial GLM, logit link, with a regulator fixed effect and
   one parameter per remaining assay x method x promoter_set cell (saturated in the
   processing factors, so no assumption about which interactions exist). SEs clustered by
   regulator (robust to overdispersion and within-TF correlation). Regulators with no
   responsive genes in any remaining condition of the slice carry no information (their
   fixed effect is -inf) and are dropped, as fixest does.
3. Interaction tests (cluster-robust Wald): each 2-way block in the 2-way model
   (all pairwise interactions + regulator) and the 3-way block in the full factorial model.
4. Contrasts as log odds ratios = weighted differences of cell effects (OR > 1: `level`
   beats `vs`): each cell vs the reference cell; for each factor, every pair of levels and
   (3+ levels) each level vs the mean of the others, averaged with equal weight over the
   other factors' levels, within each level of one other factor, and within each
   combination of the other two.

--pooled: instead of one model per perturbation dataset, fit one model per (top_n, criteria)
across all perturbation datasets. Processing effects are shared; each TF x perturbation
dataset gets its own baseline (fixed effect); SEs are still clustered by TF, because a TF's
binding data are reused across perturbation datasets. A second, heterogeneity model gives
every perturbation dataset its own cell effects; from it come per-dataset estimates
(contrasts_by_dataset.csv), a Wald test that the processing effects differ by dataset
(p_het_overall in models.csv) and, per contrast, whether that contrast differs (p_het).
Outputs go to results/pooled/<fit>/.

--min-list-fraction F: drop top-N lists with fewer than F x N genes after the tie rule (and the
other method's list for that TF x assay x promoter set). Outputs go to <results>/minlist<F>/.

Outputs (analysis-params/results/<fit>/, <fit> = "all" or "drop_<levels>"):
    contrasts.csv    one row per slice x contrast: log OR, SE, CI, p
    models.csv       one row per slice: N, regulators kept/dropped, interaction tests
    cell_means.csv   observed mean responsive % per slice x cell (after averaging)
    contrasts_by_dataset.csv  (with --pooled) per-dataset contrasts from the heterogeneity model

Blacklist: these ratios were precomputed upstream, so common.drop_blacklisted() cannot be
applied here; whether blacklisted targets were excluded upstream is unverified.

Usage:
    uv run analysis-params/fit_params_models.py                                  # all options
    uv run analysis-params/fit_params_models.py --drop intergenic kang mindel      # 500 bp promoters only
    uv run analysis-params/fit_params_models.py --pooled --drop intergenic         # pooled
"""

import argparse
import itertools
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
SLICE = ["perturbation_db", "top_n", "criteria"]
FACTORS = ["assay", "method", "promoter_set"]

ASSAY_NAMES = {"rossi_500bp": "ChIP-exo", "chec_m2025_500bp": "ChEC"}
LEVELS = {  # first level is the reference
    "assay": ["ChIP-exo", "ChEC"],
    "method": ["peak_calling", "promoter_enrichment"],
    "promoter_set": ["intergenic", "kang", "mindel", "500bp"],
}
FACTOR_OF = {lv: f for f, lvs in LEVELS.items() for lv in lvs}
CELL_TERM = "C(cell, Treatment({ref!r}))"
EXCLUDE_DATASETS = ["hughes_knockout", "hughes_overexpression"]
DATA = {
    "v1": dict(file="method_promoter_lm_data.csv", results=RESULTS,
               duplicate_slices=[("hu_reimand", "Stringent")]),  # identical to Relaxed in v1
    "v2": dict(file="method_promoter_lm_data_v2.csv", results=RESULTS / "v2", duplicate_slices=[]),
    # v2 with each promoter-enrichment list truncated to its peak-calling partner's length
    # (build_matched_length.py); n_responsive may be fractional at tied cutoffs.
    "v2matched": dict(file="method_promoter_lm_data_v2_matched.csv", results=RESULTS / "v2_matched",
                      duplicate_slices=[]),
    # as v2matched, but peak-calling genes ranked by the sum of their peak scores, not the max
    # as v2matched, but Hackett at 30 min (the app's default since 2026-10-09) instead of 45
    "v2h30matched": dict(file="method_promoter_lm_data_v2_h30_matched.csv",
                         results=RESULTS / "v2_h30_matched", duplicate_slices=[]),
    # as v2h30matched, but one probe row per (sample, TF, gene) in the perturbation data (strongest effect kept)
    "v2h30dedupmatched": dict(file="method_promoter_lm_data_v2_h30_dedup_matched.csv",
                              results=RESULTS / "v2_h30_dedup_matched", duplicate_slices=[]),
    "v2matched_sum": dict(file="method_promoter_lm_data_v2_matched_sum.csv",
                          results=RESULTS / "v2_matched_sum", duplicate_slices=[]),
}


def round_name(drop: list[str]) -> str:
    return "drop_" + "_".join(drop) if drop else "all"


def load(data: str = "v2", min_list_fraction: float = 0.0) -> pd.DataFrame:
    x = pd.read_csv(HERE / DATA[data]["file"])
    x = x[~x.perturbation_db.isin(EXCLUDE_DATASETS)]
    for db, crit in DATA[data]["duplicate_slices"]:
        x = x[~((x.perturbation_db == db) & (x.criteria == crit))]
    x = (x.groupby(SLICE + ["regulator_locus_tag", "assay", "method", "promoter_set"], as_index=False)
          .agg(ratio=("responsive_ratio", "mean"), n=("n", "mean"), n_samples=("n", "size")))
    if min_list_fraction:
        # Drop lists shorter than min_list_fraction x N, then (as the app's full-overlap floor
        # does) drop the other method's list for that TF x assay x promoter set, so method
        # comparisons stay paired.
        x = x[x.n >= np.ceil(min_list_fraction * x.top_n)]
        pair = SLICE + ["regulator_locus_tag", "assay", "promoter_set"]
        x = x[x.groupby(pair).method.transform("nunique") == 2]
    x["assay"] = x.assay.map(ASSAY_NAMES)
    x["cell"] = x.assay + "|" + x.method + "|" + x.promoter_set
    x["dataset"] = x.perturbation_db
    x["unit"] = x.regulator_locus_tag  # fixed-effect unit
    return x


def pool(x: pd.DataFrame) -> pd.DataFrame:
    """One slice per (top_n, criteria) across datasets; baselines per TF x dataset."""
    return x.assign(unit=x.regulator_locus_tag + "|" + x.dataset, perturbation_db="pooled")


def remaining_levels(drop: list[str]) -> dict[str, list[str]]:
    return {f: [lv for lv in lvs if lv not in drop] for f, lvs in LEVELS.items()}


def apply_drop(x: pd.DataFrame, drop: list[str]) -> pd.DataFrame:
    for lv in drop:
        x = x[x[FACTOR_OF[lv]] != lv]
    return x


# ---------------------------------------------------------------- model fitting

def fit(formula: str, d: pd.DataFrame):
    groups = pd.factorize(d.regulator_locus_tag)[0]
    model = smf.glm(formula, d, family=sm.families.Binomial(), var_weights=d.n)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model.fit(cov_type="cluster", cov_kwds={"groups": groups})


def informative(d: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    resp = d.groupby("unit").ratio.agg(["min", "max"])
    bad = resp.index[(resp["max"] == 0) | (resp["min"] == 1)]
    return d[~d.unit.isin(bad)], len(bad)


def factor_term(f: str, levels: dict) -> str:
    return f"C({f}, Treatment({levels[f][0]!r}))"


def interaction_tests(d: pd.DataFrame, levels: dict) -> dict[str, float]:
    """Wald p for each 2-way block (2-way model) and the 3-way block (full factorial model)."""
    varying = [f for f in FACTORS if len(levels[f]) > 1]
    terms = {f: factor_term(f, levels) for f in varying}
    out = {}
    if len(varying) < 2:
        return out

    def block_p(res, fs):
        names = list(res.params.index)
        hit = [n for n in names if n.count(":") == len(fs) - 1
               and all(n.count(terms[f]) == 1 for f in fs) and "C(unit)" not in n]
        r = np.array([[float(n == h) for n in names] for h in hit])
        return float(res.wald_test(r, scalar=True).pvalue)

    pairs = list(itertools.combinations(varying, 2))
    two = fit("ratio ~ " + " + ".join(f"{terms[a]}*{terms[b]}" for a, b in pairs)
              + " + C(unit)", d)
    for a, b in pairs:
        out[f"p_{a}:{b}"] = block_p(two, (a, b))
    if len(varying) == 3:
        full = fit("ratio ~ " + "*".join(terms[f] for f in varying) + " + C(unit)", d)
        out["p_3way"] = block_p(full, tuple(varying))
    return out


# ---------------------------------------------------------------- contrasts

def contrast_defs(levels: dict) -> list[dict]:
    cells = list(itertools.product(*(levels[f] for f in FACTORS)))
    defs = []

    def sel(**want):
        return [c for c in cells
                if all(c[FACTORS.index(f)] in (v if isinstance(v, list) else [v]) for f, v in want.items())]

    def diff(plus, minus):
        w: dict[tuple, float] = {}
        for c in plus:
            w[c] = w.get(c, 0) + 1 / len(plus)
        for c in minus:
            w[c] = w.get(c, 0) - 1 / len(minus)
        return {c: v for c, v in w.items() if abs(v) > 1e-12}

    for c in cells:
        defs.append(dict(kind="cell", factor="", level="", vs="", **dict(zip(FACTORS, c)), w={c: 1.0}))

    for f in FACTORS:
        lvs = levels[f]
        if len(lvs) < 2:
            continue
        comparisons = [(b, a, [a]) for a, b in itertools.combinations(lvs, 2)]
        if len(lvs) >= 3:
            comparisons += [(lv, "others", [o for o in lvs if o != lv]) for lv in lvs]
        others = [g for g in FACTORS if g != f]
        conditions = [{}]
        conditions += [{g: v} for g in others for v in levels[g] if len(levels[g]) > 1]
        g1, g2 = others
        if len(levels[g1]) > 1 and len(levels[g2]) > 1:
            conditions += [{g1: v1, g2: v2} for v1 in levels[g1] for v2 in levels[g2]]
        for level, vs, vs_levels in comparisons:
            for cond in conditions:
                w = diff(sel(**{f: level}, **cond), sel(**{f: vs_levels}, **cond))
                defs.append(dict(kind="effect", factor=f, level=level, vs=vs,
                                 **{g: cond.get(g, "") for g in others}, **{f: ""}, w=w))
    for d in defs:
        d["contrast"] = contrast_name(d)
    return defs


def contrast_name(d: dict) -> str:
    if d["kind"] == "cell":
        return "cell: " + ", ".join(d[f] for f in FACTORS)
    cond = [d[g] for g in FACTORS if g != d["factor"] and d[g]]
    return f"{d['factor']}: {d['level']} vs {d['vs']}" + (" | " + ", ".join(cond) if cond else "")


def cell_vector(res, w: dict[tuple, float], ref: tuple) -> np.ndarray:
    """Coefficient vector for a weighted sum of cell effects (reference cell effect = 0)."""
    names = list(res.params.index)
    term = CELL_TERM.format(ref="|".join(ref))
    L = np.zeros(len(names))
    for cell, wt in w.items():
        if cell != ref:
            L[names.index(f"{term}[T.{'|'.join(cell)}]")] += wt
    return L


def evaluate(res, defs: list[dict], ref: tuple) -> pd.DataFrame:
    beta, cov = res.params.to_numpy(), res.cov_params().to_numpy()
    rows = []
    for d in defs:
        L = cell_vector(res, d["w"], ref)
        est, se = float(L @ beta), float(np.sqrt(max(L @ cov @ L, 0)))  # clip -0 rounding
        rows.append({k: v for k, v in d.items() if k != "w"} | dict(
            log_or=est, se=se, ci_lo=est - 1.96 * se, ci_hi=est + 1.96 * se,
            p=2 * stats.norm.sf(abs(est / se)) if se > 0 else np.nan))
    return pd.DataFrame(rows)


def equality_tests(res, defs: list[dict], levels: dict, ref: tuple) -> dict[str, float]:
    """Wald p that all levels of a factor are equal: averaged over the other factors
    (k-1 df; p_equal_<f>_avg) and within every combination of the other factors (p_equal_<f>_all)."""
    out = {}
    for f, lvs in levels.items():
        if len(lvs) < 2:
            continue
        others = [g for g in FACTORS if g != f and len(levels[g]) > 1]
        base = [d for d in defs if d["kind"] == "effect" and d["factor"] == f
                and d["vs"] == lvs[0] and d["level"] in lvs[1:]]
        for tag, keep in [("avg", lambda d: all(d[g] == "" for g in FACTORS if g != f)),
                          ("all", lambda d: all(d[g] != "" for g in others))]:
            rows = np.array([cell_vector(res, d["w"], ref) for d in base if keep(d)])
            try:
                out[f"p_equal_{f}_{tag}"] = float(res.wald_test(rows, scalar=True).pvalue)
            except (np.linalg.LinAlgError, ValueError):
                out[f"p_equal_{f}_{tag}"] = np.nan
    return out


def heterogeneity(d: pd.DataFrame, defs: list[dict], ref: tuple):
    """Pooled slice: refit with separate cell effects per perturbation dataset.

    Returns (p that all processing effects are equal across datasets, per-dataset contrasts,
    per-contrast heterogeneity p)."""
    datasets = sorted(d.dataset.unique())
    cells = [c for c in (next(iter(x["w"])) for x in defs if x["kind"] == "cell") if c != ref]
    col = {(ds, c): f"h{i}_{j}" for i, ds in enumerate(datasets) for j, c in enumerate(cells)}
    d = d.copy()
    for (ds, c), name in col.items():
        d[name] = ((d.dataset == ds) & (d.cell == "|".join(c))).astype(float)
    res = fit("ratio ~ C(unit) + " + " + ".join(col.values()), d)
    names = list(res.params.index)
    beta, cov = res.params.to_numpy(), res.cov_params().to_numpy()

    def vec(ds, w):
        L = np.zeros(len(names))
        for c, wt in w.items():
            if c != ref:
                L[names.index(col[(ds, c)])] += wt
        return L

    def wald(rows):
        try:
            return float(res.wald_test(np.array(rows), scalar=True).pvalue)
        except (np.linalg.LinAlgError, ValueError):
            return np.nan

    p_overall = wald([vec(ds, {c: 1}) - vec(datasets[0], {c: 1}) for ds in datasets[1:] for c in cells])
    rows, p_het = [], {}
    for x in defs:
        for ds in datasets:
            L = vec(ds, x["w"])
            est, se = float(L @ beta), float(np.sqrt(max(L @ cov @ L, 0)))
            rows.append({k: v for k, v in x.items() if k != "w"} | dict(
                dataset=ds, log_or=est, se=se, ci_lo=est - 1.96 * se, ci_hi=est + 1.96 * se,
                p=2 * stats.norm.sf(abs(est / se)) if se > 0 else np.nan))
        if x["kind"] == "effect":
            p_het[x["contrast"]] = wald([vec(ds, x["w"]) - vec(datasets[0], x["w"]) for ds in datasets[1:]])
    return p_overall, pd.DataFrame(rows), p_het


def fit_round(x: pd.DataFrame, drop: list[str]):
    """Fit every slice with `drop` removed."""
    levels = remaining_levels(drop)
    ref = tuple(levels[f][0] for f in FACTORS)
    defs = contrast_defs(levels)
    formula = f"ratio ~ {CELL_TERM.format(ref='|'.join(ref))} + C(unit)"
    all_c, all_m, all_ds = [], [], []
    for key, d in apply_drop(x, drop).groupby(SLICE):
        slice_ = dict(zip(SLICE, key))
        d, n_bad = informative(d)
        res = fit(formula, d)
        c = evaluate(res, defs, ref).assign(**slice_)
        het = {}
        if d.dataset.nunique() > 1:
            p_overall, by_ds, p_het = heterogeneity(d, defs, ref)
            c["p_het"] = c.contrast.map(p_het)
            all_ds.append(by_ds.assign(**slice_))
            het = dict(p_het_overall=p_overall)
        all_c.append(c)
        all_m.append(slice_ | dict(n_cells=len(d), n_regulators=d.regulator_locus_tag.nunique(),
                                   n_units=d.unit.nunique(), n_datasets=d.dataset.nunique(),
                                   n_dropped_no_response=n_bad)
                     | interaction_tests(d, levels) | equality_tests(res, defs, levels, ref) | het)
    contr = pd.concat(all_c)
    contr = contr[SLICE + [c for c in contr.columns if c not in SLICE]]
    by_dataset = pd.concat(all_ds) if all_ds else None
    return contr, pd.DataFrame(all_m), by_dataset


def main(drop: list[str], pooled: bool, data: str, min_list_fraction: float = 0.0) -> None:
    base = DATA[data]["results"] / (f"minlist{min_list_fraction:g}" if min_list_fraction else "")
    out = base / ("pooled" if pooled else "") / round_name(drop)
    out.mkdir(parents=True, exist_ok=True)
    x = load(data, min_list_fraction)
    x = pool(x) if pooled else x
    print(f"{len(x):,} cells after averaging replicates; dropping {drop or 'nothing'}")
    contr, models, by_dataset = fit_round(x, drop)
    if by_dataset is not None:
        by_dataset.to_csv(out / "contrasts_by_dataset.csv", index=False)
    sub = apply_drop(x, drop)
    cell_means = (sub.groupby(SLICE + FACTORS, as_index=False)
                  .agg(mean_pct=("ratio", lambda r: 100 * r.mean()), n_regulators=("ratio", "size")))
    contr.to_csv(out / "contrasts.csv", index=False)
    models.to_csv(out / "models.csv", index=False)
    cell_means.to_csv(out / "cell_means.csv", index=False)

    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_rows", 200)
    print("\nInteraction tests (Wald p, cluster-robust)" + ("" if pooled else ", Relaxed") + ":")
    print((models if pooled else models[models.criteria == "Relaxed"]).round(4).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--drop", nargs="*", default=[], choices=list(FACTOR_OF),
                    help="levels to remove before fitting")
    ap.add_argument("--data", default="v2h30dedupmatched", choices=list(DATA), help="input data version")
    ap.add_argument("--min-list-fraction", type=float, default=0.0,
                    help="drop top-N lists with n < this x N (and the paired list); outputs go to "
                         "<results>/minlist<f>/")
    ap.add_argument("--pooled", action="store_true", help="one model across perturbation datasets")
    a = ap.parse_args()
    main(a.drop, a.pooled, a.data, a.min_list_fraction)
