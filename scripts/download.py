"""Download BrentLab yeast datasets from Hugging Face into data/<dataset>/.

Downloaded data is not versioned (data/ is gitignored); rerun this to re-fetch.

Usage:
    uv run scripts/download.py                      # list datasets in the collection
    uv run scripts/download.py hackett_2020         # list configs for a dataset
    uv run scripts/download.py hackett_2020 hackett_2020_analysis_set [more configs...]
    uv run scripts/download.py hackett_2020 --all   # whole repo
"""

import argparse
import sys
from pathlib import Path

import yaml
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

ORG = "BrentLab"
COLLECTION = f"{ORG}/yeastresources"
DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def read_configs(dataset: str) -> dict[str, dict]:
    """Parse the dataset card's YAML header into {config_name: config}."""
    readme = hf_hub_download(f"{ORG}/{dataset}", "README.md", repo_type="dataset")
    header = Path(readme).read_text().split("---")[1]
    return {c["config_name"]: c for c in yaml.safe_load(header).get("configs", [])}


def config_patterns(config: dict) -> list[str]:
    patterns = []
    for entry in config.get("data_files", []):
        paths = entry["path"] if isinstance(entry, dict) else entry
        patterns.extend([paths] if isinstance(paths, str) else paths)
    return patterns


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("dataset", nargs="?")
    parser.add_argument("configs", nargs="*")
    parser.add_argument("--all", action="store_true", help="download the entire repo")
    args = parser.parse_args()

    if not args.dataset:
        for item in HfApi().get_collection(COLLECTION).items:
            print(item.item_id.removeprefix(f"{ORG}/"))
        return

    configs = read_configs(args.dataset)
    if not args.configs and not args.all:
        for name, c in configs.items():
            print(f"{name:60s} {c.get('dataset_type', '')}")
        return

    patterns = ["README.md"]
    if not args.all:
        unknown = set(args.configs) - configs.keys()
        if unknown:
            sys.exit(f"Unknown config(s) for {args.dataset}: {', '.join(sorted(unknown))}")
        for name in args.configs:
            patterns.extend(config_patterns(configs[name]))

    path = snapshot_download(
        f"{ORG}/{args.dataset}",
        repo_type="dataset",
        local_dir=DATA_DIR / args.dataset,
        allow_patterns=None if args.all else patterns,
    )
    print(path)


if __name__ == "__main__":
    main()
