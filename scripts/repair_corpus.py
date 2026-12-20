"""Repair a mixed-source corpus back to the PDF-spec 5,000 abstracts.

Why this exists (verified 2026-12-19): peher's local articles.jsonl held
6,000 records = 5,000 source=scientific_papers/pubmed + 1,000
source=pubmedqa/context merged locally. PubMedQA contexts are the evaluation
gold articles, so they must not be in the corpus. This tool keeps exactly
the scientific_papers/pubmed records and moves every other record to
data/processed/removed_non_corpus_records.jsonl (preserved, never deleted).

Safe by default: WITHOUT --apply it is a dry-run and writes nothing.
With --apply it first copies the current processed files to a timestamped
backup (data/processed_backup_YYYYMMDD_HHMMSS) and refuses to proceed if
the backup fails or the kept records do not validate at exactly the
expected count. Idempotent: an already-clean corpus is a no-op.

After applying, chunk files and the Neo4j graph built from the old corpus
are stale. Rebuild in this order:
  python scripts/download_data.py --validate-only
  python scripts/build_chunks.py
  python scripts/ingest_graph.py --reset-graph --confirm-reset-graph
  python scripts/ingest_graph.py --strategies fixed sentence semantic --skip-similar
  python scripts/ingest_graph.py --strategies semantic --replace-similar
  python scripts/ingest_graph.py --validate-only
(Back up/export Neo4j before the reset; the reset only deletes
Article/Chunk/Entity graph data, never credentials or .env.)
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, "src")
from graphrag.config import SETTINGS
from graphrag.data import DEFAULT_CORPUS_SIZE, repair_corpus

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--apply", action="store_true",
                   help="actually separate non-corpus records (default: dry-run)")
    p.add_argument("--expected-count", type=int, default=SETTINGS.corpus_size,
                   help=f"expected corpus abstracts (PDF spec default "
                        f"{DEFAULT_CORPUS_SIZE})")
    p.add_argument("--data-dir", type=Path, default=SETTINGS.data_dir,
                   help="data directory containing processed/ (default: data/)")
    p.add_argument("--backup-dir", type=Path, default=None,
                   help="backup destination (default: timestamped "
                        "data/processed_backup_YYYYMMDD_HHMMSS)")
    args = p.parse_args()
    report = repair_corpus(args.data_dir / "processed",
                           expected_count=args.expected_count,
                           apply=args.apply, backup_dir=args.backup_dir)
    print(json.dumps(report, indent=2))
    if not report["ok"]:
        print("\nREPAIR NOT DONE:", "; ".join(report["errors"]))
        sys.exit(1)
    if report["already_clean"]:
        print(f"\nCorpus already clean: {report['kept_count']} "
              "scientific_papers/pubmed records, nothing to repair.")
    elif report["dry_run"]:
        print(f"\nDRY-RUN: would keep {report['kept_count']} corpus records "
              f"and move {report['removed_count']} non-corpus record(s) "
              f"{report['removed_sources']} to a separate file. "
              "Nothing was written. Re-run with --apply to do it.")
    else:
        print(f"\nREPAIRED: kept {report['kept_count']} corpus records; "
              f"moved {report['removed_count']} non-corpus record(s) to "
              f"{report['removed_path']}; backup at {report['backup_dir']}.")
        print("Next: rebuild chunks, reset the stale graph, re-ingest "
              "(exact commands in this script's header / README).")




