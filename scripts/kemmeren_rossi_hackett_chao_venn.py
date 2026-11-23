"""Overlap of regulator sets: Shorkie induction RNA-seq vs Hackett vs Rossi ChIP-exo (by locus tag)."""
import sys
import polars as pl
sys.path.insert(0, "scripts")
import common

feat = pl.read_parquet(common.ROOT / "data/yeast_genome_resources/brentlab_features.parquet")
feat = feat.filter(pl.col("locus_tag").is_not_null())
by_sym = dict(zip(feat["symbol"], feat["locus_tag"]))
by_loc = set(feat["locus_tag"])
by_alias = {}
for lt, al in zip(feat["locus_tag"], feat["alias"]):
    for a in (al or "").split(","):
        by_alias.setdefault(a.strip().upper(), lt)

def to_locus(name):
    if name in by_loc: return name
    if name in by_sym: return by_sym[name]
    return by_alias.get(name.upper())

sheet = pl.read_csv(common.ROOT / "data/shorkie/sheet.txt", separator="\t")
rna = sheet.filter(pl.col("group") == "RNA-Seq").with_columns(
    pl.col("identifier").str.extract(r"^(.+)_T\d+_S\d+$", 1).str.replace("_", "-").alias("name"))
names = sorted(set(rna["name"]))
mapped = {n: to_locus(n) for n in names}
unmapped = [n for n, v in mapped.items() if v is None]
S = {v for v in mapped.values() if v}
print("Shorkie names", len(names), "unmapped", unmapped)

def load(path):
    d = pl.read_parquet(common.ROOT / path, columns=["regulator_locus_tag"])
    return set(common.drop_blacklisted(d)["regulator_locus_tag"].drop_nulls())
H = load("data/hackett_2020/hackett_2020_analysis_set.parquet")
R = load("data/rossi_2021/rossi_2021_metadata_sample.parquet")
S -= set(common.blacklisted_loci())

print(f"Shorkie {len(S)} | Hackett {len(H)} | Rossi {len(R)}")
print(f"Shorkie∩Hackett {len(S&H)} | Shorkie∪Hackett {len(S|H)}")
print(f"Hackett∩Rossi {len(H&R)} | Shorkie∩Rossi {len(S&R)}")
print(f"(Hackett∪Shorkie)∩Rossi {len((H|S)&R)}  [Hackett-only part {len(H&R)}, Shorkie-only added {len((S-H)&R)}]")

sym = dict(zip(feat["locus_tag"], feat["symbol"]))
pl.DataFrame({"locus_tag": sorted(S|H|R)}).with_columns(
    pl.col("locus_tag").replace_strict(sym, default=None).alias("symbol"),
    pl.col("locus_tag").is_in(list(S)).alias("shorkie"),
    pl.col("locus_tag").is_in(list(H)).alias("hackett"),
    pl.col("locus_tag").is_in(list(R)).alias("rossi_chipexo"),
).write_csv(common.ROOT / "results/regulator_overlap_shorkie_hackett_rossi.csv")

# ---- Kemmeren 2014 deletion regulators ----
k = pl.read_parquet(common.ROOT / "data/kemmeren_2014/kemmeren_2014.parquet",
                    columns=["regulator_locus_tag", "functional_category"]).unique()
k = common.drop_blacklisted(k)
K_all = set(k["regulator_locus_tag"])
K_tf = set(k.filter(pl.col("functional_category") == "gene-specific transcription factor")["regulator_locus_tag"])
print(f"\nKemmeren all deletions {len(K_all)} | gene-specific TFs {len(K_tf)}")
for label, K in (("all deletions", K_all), ("gene-specific TFs", K_tf)):
    print(f"-- vs Kemmeren {label} ({len(K)})")
    for name, X in (("Hackett", H), ("Hackett∪Shorkie", H | S), ("Shorkie", S)):
        print(f"   {name} ({len(X)}) ∩ Kemmeren = {len(X & K)}  | Kemmeren not covered: {len(K - X)}")
    print(f"   Shorkie-only contribution: {len(((S - H) & K))}")
