"""Stage 2: download + preprocess datasets (streaming, reproducible sample).

Default corpus size is 5,000 abstracts (PDF spec, SETTINGS.corpus_size).
An explicit --corpus-size override is honoured but loudly flagged.
--validate-only checks the existing local corpus (counts, unique IDs,
duplicate abstracts, missing fields) with NO download, writes
data/processed/validation_report.json, and exits non-zero on hard errors.
Re-running with a matching valid corpus is a no-op (idempotent); a
mismatched existing corpus is never overwritten without --force.
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, "src")
from graphrag.config import SETTINGS
from graphrag.data import (DEFAULT_CORPUS_SIZE, download_datasets, read_jsonl,
                           validate_corpus)

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--corpus-size", type=int, default=SETTINGS.corpus_size,
                   help=f"default {SETTINGS.corpus_size} (PDF spec)")
    p.add_argument("--seed", type=int, default=SETTINGS.random_seed)
    p.add_argument("--force", action="store_true",
                   help="overwrite an existing mismatched corpus (back it up first)")
    p.add_argument("--validate-only", action="store_true",
                   help="validate existing data/processed files, download nothing")
    args = p.parse_args()
    if args.corpus_size != DEFAULT_CORPUS_SIZE:
        print(f"WARNING: explicit --corpus-size {args.corpus_size} overrides the "
              f"PDF-spec default of {DEFAULT_CORPUS_SIZE}.")
    if args.validate_only:
        processed = SETTINGS.data_dir / "processed"
        articles_path = processed / "articles.jsonl"
        if not articles_path.exists():
            print(f"ERROR: {articles_path} not found; nothing to validate. "
                  "Run without --validate-only to download.")
            sys.exit(2)
        articles = list(read_jsonl(articles_path))
        qa_path = processed / "pubmedqa.jsonl"
        qa = list(read_jsonl(qa_path)) if qa_path.exists() else None
        report = validate_corpus(articles, expected_count=args.corpus_size, qa=qa)
        (processed / "validation_report.json").write_text(
            json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
        sys.exit(0 if report["ok"] else 1)
    stats = download_datasets(SETTINGS.data_dir, args.corpus_size, args.seed,
                              force=args.force)
    print(json.dumps(stats, indent=2))
    if stats.get("reused_existing"):
        print("\nExisting corpus already valid at requested size/seed; reused "
              "without downloading (use --force to re-download).")
    if stats.get("overlap", {}).get("id_overlap", 0) == 0:
        print("\nWARNING: 0 ID overlap (scientific_papers has no PMID). "
              "See IMPLEMENTATION_STATUS.md before evaluation.")




