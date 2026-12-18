"""Stage 2: download + preprocess datasets (streaming, reproducible sample)."""
import argparse, json, sys
sys.path.insert(0, "src")
from graphrag.config import SETTINGS
from graphrag.data import download_datasets

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--corpus-size", type=int, default=5000)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    stats = download_datasets(SETTINGS.data_dir, args.corpus_size, args.seed)
    print(json.dumps(stats, indent=2))
    if stats.get("overlap", {}).get("id_overlap", 0) == 0:
        print("\nWARNING: 0 ID overlap (scientific_papers has no PMID). "
              "See IMPLEMENTATION_STATUS.md before evaluation.")
