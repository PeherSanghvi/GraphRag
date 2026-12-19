"""Stage 4 / PDF Phase 2: ingest articles+chunks+entities into Neo4j.

Idempotent (MERGE keys): re-running does not inflate counts. Verify any time
with --validate-only (counts per strategy/relationship type + integrity
checks, no writes).

Examples (from the repo root, venv active):
  python scripts/ingest_graph.py --strategies fixed sentence --skip-similar
  python scripts/ingest_graph.py --strategies semantic --skip-similar
  python scripts/ingest_graph.py --strategies semantic --replace-similar
  python scripts/ingest_graph.py --validate-only
SEMANTIC_SIMILAR creation is O(n^2) pair comparisons (numpy-blocked); the
--similar-max-chunks guard refuses oversized inputs instead of hanging.
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, "src")
from graphrag.chunker import STRATEGIES
from graphrag.config import SETTINGS
from graphrag.data import read_jsonl
from graphrag.embeddings import get_embedder
from graphrag.entities import SciSpacyExtractor
from graphrag.graph import GraphStore


def _load_jsonl(path: Path, what: str) -> list[dict]:
    if not path.exists():
        sys.exit(f"Missing {what} file: {path}\n"
                 "Run the earlier stages first (scripts/download_data.py, "
                 "then scripts/build_chunks.py).")
    rows = list(read_jsonl(path))
    if not rows:
        sys.exit(f"{what} file is empty: {path}")
    return rows


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--strategies", nargs="+", default=list(STRATEGIES),
                   choices=list(STRATEGIES))
    p.add_argument("--similarity-threshold", type=float, default=0.85)
    p.add_argument("--skip-similar", action="store_true",
                   help="skip SEMANTIC_SIMILAR pass (edges can be added later)")
    p.add_argument("--replace-similar", action="store_true",
                   help="delete existing SEMANTIC_SIMILAR edges for these "
                        "strategies before recreating (threshold changed)")
    p.add_argument("--similar-max-chunks", type=int, default=30_000,
                   help="guard for the O(n^2) similar pass")
    p.add_argument("--validate-only", action="store_true",
                   help="print graph validation (counts + integrity) and exit")
    args = p.parse_args()
    if not (0.0 < args.similarity_threshold < 1.0):
        p.error("--similarity-threshold must be in (0, 1)")

    graph = GraphStore(SETTINGS)
    try:
        print("ping:", graph.ping(), "plugins:", graph.plugin_status())
        if args.validate_only:
            report = graph.validate_graph()
            print(json.dumps(report, indent=2))
            print("VALIDATION OK" if report["ok"] else
                  f"VALIDATION VIOLATIONS: {report['violations']}")
            return 0 if report["ok"] else 1
        graph.create_schema()
        articles = _load_jsonl(SETTINGS.data_dir / "processed" / "articles.jsonl",
                               "articles")
        print("articles ingested (unique):", graph.ingest_articles(articles))
        embedder = get_embedder(SETTINGS.embedding_model)
        extractor = SciSpacyExtractor()
        for strategy in args.strategies:
            chunks = _load_jsonl(
                SETTINGS.data_dir / "chunks" / f"chunks_{strategy}.jsonl",
                f"{strategy} chunks")
            wrong = [c["chunk_id"] for c in chunks
                     if c.get("strategy") != strategy]
            if wrong:
                sys.exit(f"chunks_{strategy}.jsonl contains {len(wrong)} rows "
                         f"with a different strategy (e.g. {wrong[0]}); "
                         "rebuild chunks before ingesting.")
            embeddings, entities = [], []
            for i in range(0, len(chunks), 64):
                batch = chunks[i:i + 64]
                embeddings.extend(embedder.encode([c["text"] for c in batch]))
                entities.extend(extractor.extract_batch([c["text"] for c in batch]))
                print(f"  {strategy}: embedded+extracted "
                      f"{min(i + 64, len(chunks))}/{len(chunks)}", flush=True)
            print(strategy, "chunks ingested (unique):",
                  graph.ingest_chunks(chunks, embeddings, entities))
            if not args.skip_similar:
                print(strategy, "SEMANTIC_SIMILAR edges:",
                      graph.create_semantic_similar(
                          chunks, embeddings, args.similarity_threshold,
                          max_chunks=args.similar_max_chunks,
                          prune_existing=args.replace_similar))
        report = graph.validate_graph()
        print("graph stats:", json.dumps(report["counts"]))
        print("integrity violations:", report["violations"] or "none",
              "| warnings:", report["warnings"] or "none")
        return 0 if report["ok"] else 1
    finally:
        graph.close()


if __name__ == "__main__":
    sys.exit(main())
