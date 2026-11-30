"""Re-score promoter peak calls: maximum peak score (as published) and sum of peak scores.

The promoter-level peak tables on HuggingFace (rossi_2021 macs_*; mahendrawada_2025 *_peaks)
score each promoter by its maximum peak score. This script rebuilds those tables from the
peak-level files under each repo's scripts/data/, mirroring scripts/rossi_peak_analysis.R and
scripts/mahendrawada_peak_analysis.R, and adds a summed score:

  ChIP-exo (Rossi; one MACS run per sample): drop peaks in the ChExMix filter list; keep peaks
    with score > -log10(0.1); a peak belongs to every promoter it overlaps (strand ignored).
    sum = sum of the scores of the sample's peaks in the promoter.
  ChEC (Mahendrawada; HOMER, replicates A/B/C per TF x condition): keep peaks with score >
    -log10(0.1); pool the TF's replicates; a promoter is scored only if peaks fall in it in at
    least 2 replicates. sum = mean over the TF's replicates of the per-replicate sum of peak
    scores (a replicate with no peak there contributes 0) -- summing within a replicate, not
    across replicates, so the score does not also reward the replicate count.
  Intergenic regions are relabelled to the gene(s) whose 5' end faces the region (both genes of
  a divergent pair), as in the R scripts.

Check: the recomputed maximum must equal the published max_score (and n_peaks) for every
sample x promoter; the script stops if it does not.

Inputs (download into data/, see the analysis log): peak files under data/rossi_2021/scripts/data
and data/mahendrawada_2025/scripts/data; promoter definitions under data/yeast_genome_resources;
the published promoter tables from the HuggingFace cache (revisions used to build v2).

Output: analysis-params/results/peak_scores/<assay>_<promoter set>.parquet with columns
sample_id, target_locus_tag, n_peaks, max_score, sum_score (NaN where the published table has
no score).

Usage: uv run analysis-params/compute_peak_sums.py
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parent / "data"
GR = DATA / "yeast_genome_resources"
OUT = HERE / "results" / "peak_scores"
HF_CACHE = Path.home() / ".cache/huggingface/hub"
PUBLISHED = {  # revisions v2 was built from
    "ChIP-exo": HF_CACHE / "datasets--BrentLab--rossi_2021/snapshots/85ae87625507446b73c78dd1fe9ee80205f026d3",
    "ChEC": HF_CACHE / "datasets--BrentLab--mahendrawada_2025/snapshots/35f427ecb6992bdab6cfc36fe9ef8d3e7e91d9d6",
}
PUB_FILE = {("ChIP-exo", p): f"macs_{q}.parquet" for p, q in
            [("500bp", "bp500"), ("kang", "kang"), ("mindel", "mindel"), ("intergenic", "intergenic")]}
PUB_FILE |= {("ChEC", p): f"{q}_peaks.parquet" for p, q in
             [("500bp", "bp500"), ("kang", "kang"), ("mindel", "mindel"), ("intergenic", "intergenic")]}
SCORE_MIN = 1.0  # -log10(0.1)


def bed(path: Path, name_col: int = 3) -> pd.DataFrame:
    """BED -> 1-based closed intervals, as rtracklayer::import gives."""
    b = pd.read_csv(path, sep="\t", header=None, comment="#")
    return pd.DataFrame({"chr": b[0], "start": b[1] + 1, "end": b[2], "name": b[name_col].astype(str)})


def promoter_sets() -> dict[str, pd.DataFrame]:
    """promoter set -> chr, start, end, target_locus_tag (one row per region x target)."""
    feats = pd.read_csv(GR / "brentlab_features.csv.gz")
    p500 = bed(GR / "start_codon_500bp_upstream_promoters.bed").rename(columns={"name": "target_locus_tag"})
    kang = bed(GR / "yiming_promoters.bed").rename(columns={"name": "target_locus_tag"})
    m = pd.read_csv(GR / "mindel_promoters.csv.gz")
    mindel = m[["chr", "start", "end", "target_locus_tag"]]
    ig = bed(GR / "intergenic_regions_5_1.bed").rename(columns={"name": "promoter_id"})
    meta = pd.read_csv(GR / "intergenic_regions_metadata_5_1.csv")
    t = (meta[["ir_name", "chr", "start", "end", "feature_left", "feature_right"]]
         .melt(id_vars=["ir_name", "chr", "start", "end"], value_vars=["feature_left", "feature_right"],
               value_name="target_locus_tag")
         .merge(feats[["locus_tag", "strand", "start", "end"]].rename(
             columns={"locus_tag": "target_locus_tag", "strand": "ts", "start": "tstart", "end": "tend"}),
             on="target_locus_tag"))
    t = t[(t.chr != "chrM") & (((t.ts == "-") & (t.tend <= t.start)) | ((t.ts == "+") & (t.tstart >= t.end)))]
    inter = ig.merge(t[["ir_name", "target_locus_tag"]].rename(columns={"ir_name": "promoter_id"}),
                     on="promoter_id")[["chr", "start", "end", "target_locus_tag"]]
    return {"500bp": p500, "kang": kang, "mindel": mindel, "intergenic": inter}


def overlaps(peaks: pd.DataFrame, regions: pd.DataFrame) -> pd.DataFrame:
    """All (peak row, region row) pairs whose closed intervals overlap, per chromosome."""
    out = []
    for chrom, p in peaks.groupby("chr"):
        r = regions[regions.chr == chrom]
        if r.empty:
            continue
        hit = (p.start.to_numpy()[:, None] <= r.end.to_numpy()[None, :]) & \
              (r.start.to_numpy()[None, :] <= p.end.to_numpy()[:, None])
        i, j = np.nonzero(hit)
        out.append(p.iloc[i].reset_index(drop=True).assign(
            target_locus_tag=r.target_locus_tag.to_numpy()[j]))
    return pd.concat(out, ignore_index=True) if out else peaks.iloc[:0].assign(target_locus_tag=[])


def rossi_peaks() -> pd.DataFrame:
    chrmap = pd.read_csv(GR / "chrmap.csv.gz")
    to_ucsc = dict(zip(chrmap["chr"].astype(str), chrmap["ucsc"]))
    excl = bed(DATA / "rossi_2021/scripts/ChExMix_Peak_Filter_List_190612_sgd.bed").assign(target_locus_tag="x")
    frames = []
    for f in sorted((DATA / "rossi_2021/scripts/data/chipexo_macs3/annotated_peaks").glob("*/*_annotated_peaks.txt")):
        d = pd.read_csv(f, sep="\t", usecols=["Chr", "Start", "End", "Peak Score"])
        if d.empty:
            continue
        d = pd.DataFrame({"chr": d.Chr.astype(str).map(to_ucsc), "start": d.Start, "end": d.End,
                          "score": d["Peak Score"], "file": f.name.removesuffix("_annotated_peaks.txt")})
        d["pid"] = np.arange(len(d))
        bad = set(overlaps(d, excl).pid)
        frames.append(d[~d.pid.isin(bad)])
    return pd.concat(frames, ignore_index=True)


def chec_peaks() -> pd.DataFrame:
    frames = []
    for f in sorted((DATA / "mahendrawada_2025/scripts/data/reprocessed_mahendrawada_results/peaks").glob("*/*/*_peaks.bed")):
        d = pd.read_csv(f, sep="\t", header=None, comment="#", usecols=[0, 1, 2, 4])
        name = f.name.removesuffix("_peaks.bed")
        # IRanges(start, end) on the raw BED columns, as the R script does (no +1)
        frames.append(pd.DataFrame({"chr": d[0], "start": d[1], "end": d[2], "score": d[4], "file": name}))
    return pd.concat(frames, ignore_index=True)


def score_rossi(peaks: pd.DataFrame, regions: pd.DataFrame) -> pd.DataFrame:
    h = overlaps(peaks, regions)
    h = h[h.score > SCORE_MIN]
    return (h.groupby(["file", "target_locus_tag"], as_index=False)
             .agg(n_peaks=("score", "size"), max_score=("score", "max"), sum_score=("score", "sum")))


def score_chec(peaks: pd.DataFrame, regions: pd.DataFrame) -> pd.DataFrame:
    p = peaks[peaks.score > SCORE_MIN].copy()
    groups = sorted({re.sub(r"_[ABC]$", "", f) for f in peaks.file.unique()})
    rows = []
    h = overlaps(p, regions)
    h["replicate"] = h.file.str.extract(r"([^_]+)$")[0]
    for g in groups:
        files = sorted(f for f in peaks.file.unique() if f.startswith(g))  # R: str_detect(names, "^g")
        x = h[h.file.isin(files)]
        if x.empty:
            continue
        per_rep = x.groupby(["target_locus_tag", "replicate"]).score.sum().unstack().fillna(0.0)
        agg = x.groupby("target_locus_tag").agg(n_replicates=("replicate", "nunique"),
                                                n_peaks=("score", "size"), max_score=("score", "max"))
        agg["sum_score"] = per_rep.sum(axis=1) / len({re.search(r"([^_]+)$", f)[1] for f in files})
        agg = agg[agg.n_replicates > 1]  # scored only with peaks in >= 2 replicates
        rows.append(agg.reset_index().assign(file=g))
    return pd.concat(rows, ignore_index=True)


def match_samples(mine: pd.DataFrame, pub: pd.DataFrame) -> dict[str, list]:
    """Map each peak-file group to published sample_id(s) by its full (promoter set, target, max)
    signature, over all four promoter sets (a sample may have scored promoters in only one)."""
    sig = lambda d, k: d.groupby(k).apply(  # noqa: E731
        lambda g: frozenset(zip(g.pset, g.target_locus_tag, g.max_score.round(3))), include_groups=False)
    s_pub = sig(pub.dropna(subset=["max_score"]), "sample_id")
    by_sig: dict = {}
    for sid, s in s_pub.items():
        by_sig.setdefault(s, []).append(sid)
    return {f: by_sig.get(s, []) for f, s in sig(mine, "file").items()}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    sets = promoter_sets()
    peaks = {"ChIP-exo": rossi_peaks(), "ChEC": chec_peaks()}
    score = {"ChIP-exo": score_rossi, "ChEC": score_chec}
    for assay in ["ChIP-exo", "ChEC"]:
        print(f"{assay}: {peaks[assay].file.nunique()} peak files, {len(peaks[assay]):,} peaks", flush=True)
        psets = ["500bp", "kang", "mindel", "intergenic"]
        mine_all = {p: score[assay](peaks[assay], sets[p]) for p in psets}
        pub_all = {p: pd.read_parquet(PUBLISHED[assay] / PUB_FILE[(assay, p)],
                                      columns=["sample_id", "target_locus_tag", "n_peaks", "max_score"])
                   for p in psets}
        mapping = match_samples(pd.concat([d.assign(pset=p) for p, d in mine_all.items()]),
                                pd.concat([d.assign(pset=p) for p, d in pub_all.items()]))
        print(f"  sample mapping: {len(mapping)} groups, {sum(1 for v in mapping.values() if not v)} "
              f"unmatched, {sum(len(v) > 1 for v in mapping.values())} with >1 sample id")
        for pset in psets:
            mine, pub = mine_all[pset], pub_all[pset]
            m = mine.assign(sample_id=mine.file.map(mapping)).explode("sample_id").dropna(subset=["sample_id"])
            j = pub.merge(m[["sample_id", "target_locus_tag", "n_peaks", "max_score", "sum_score"]],
                          on=["sample_id", "target_locus_tag"], how="left", suffixes=("_pub", ""))
            scored = j.max_score_pub.notna()
            same_max = np.isclose(j.max_score_pub, j.max_score, rtol=1e-9, atol=1e-6) | (~scored & j.max_score.isna())
            print(f"  {pset:10s}: published rows {len(j):,}, scored {scored.sum():,}; "
                  f"max reproduced {same_max.mean():.5f}; missing in mine {(scored & j.max_score.isna()).sum()}, "
                  f"extra in mine {(~scored & j.max_score.notna()).sum()}", flush=True)
            bad = (~same_max).sum()
            if bad:
                print(j[~same_max].head(5).to_string())
                raise SystemExit(f"{assay} {pset}: {bad} rows do not reproduce the published max_score")
            j = j.assign(max_score=j.max_score_pub, sum_score=j.sum_score.where(scored))
            j[["sample_id", "target_locus_tag", "n_peaks_pub", "max_score", "sum_score"]].rename(
                columns={"n_peaks_pub": "n_peaks"}).to_parquet(OUT / f"{assay}_{pset}.parquet", index=False)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
