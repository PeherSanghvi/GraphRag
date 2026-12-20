"""Stage 4 / PDF Phase 2: ingest articles+chunks+entities into Neo4j.

Idempotent (MERGE keys): re-running does not inflate counts. Verify any time
with --validate-only (counts per strategy/relationship type + integrity
checks, no writes).

Examples (from the repo root, venv active):
  python scripts/ingest_graph.py --strategies fixed sentence --skip-similar
  python scripts/ingest_graph.py --strategies semantic --skip-similar
  python scripts/ingest_graph.py --strategies semantic --replace-similar
  python scripts/ingest_graph.py --validate-only

Corpus-repair rebuild (2026-12-19): after scripts/repair_corpus.py --apply,
the old graph is stale and ingestion MERGEs without pruning, so reset it
first. Back up/export Neo4j before resetting (e.g. neo4j-admin database
dump, or copy the Docker volume); the reset deletes only
Article/Chunk/Entity graph data, never credentials or .env, and refuses to
run without the explicit confirmation flag:
  python scripts/ingest_graph.py --reset-graph --confirm-reset-graph
Ingestion also refuses a corpus that fails validation (wrong count or
non-corpus sources such as pubmedqa/context) and chunk files referencing
articles outside the corpus, so removed QA-context articles cannot be
resurrected by stale chunks.
SEMANTIC_SIMILAR creation is O(n^2) pair comparisons (numpy-blocked); the
--similar-max-chunks guard refuses oversized inputs instead of hanging.
"""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, "src")
from graphrag.chunker import STRATEGIES
from graphrag.config import SETTINGS
from graphrag.data import read_jsonl, stale_chunk_article_ids, validate_corpus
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
    p.add_argument("--expected-articles", type=int, default=SETTINGS.corpus_size,
                   help="expected corpus size (PDF spec default 5000); "
                        "ingestion refuses a corpus that fails validation")
    p.add_argument("--reset-graph", action="store_true",
                   help="delete all Article/Chunk/Entity graph data and exit "
                        "(stale-graph rebuild after corpus repair); requires "
                        "--confirm-reset-graph")
    p.add_argument("--confirm-reset-graph", action="store_true",
                   help="explicit confirmation for --reset-graph; back up/"
                        "export Neo4j first, this cannot be undone")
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
        if args.reset_graph:
            if not args.confirm_reset_graph:
                print("REFUSING to reset: --reset-graph deletes all "
                      "Article/Chunk/Entity graph data. Back up/export "
                      "Neo4j first (neo4j-admin database dump or Docker "
                      "volume copy), then re-run with "
                      "--confirm-reset-graph. Nothing was deleted.")
                print("current counts:", json.dumps(graph.stats()))
                return 2
            result = graph.reset_graph_data(confirm=True)
            print("graph reset:", json.dumps(result, indent=2))
            print("Schema constraints/indexes kept; credentials/.env "
                  "untouched. Re-ingest from the repaired corpus next.")
            return 0
        articles = _load_jsonl(SETTINGS.data_dir / "processed" / "articles.jsonl",
                               "articles")
        corpus_report = validate_corpus(articles,
                                        expected_count=args.expected_articles)
        if not corpus_report["ok"]:
            sys.exit("ERROR: corpus validation failed, refusing to ingest: "
                     f"{corpus_report['errors']}")
        graph.create_schema()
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
            stale = stale_chunk_article_ids(chunks, articles)
            if stale:
                sys.exit(f"chunks_{strategy}.jsonl references {len(stale)} "
                         f"article_id(s) not in the corpus (e.g. {stale[0]}): "
                         "stale chunk file built from a different corpus. "
                         "Rebuild with python scripts/build_chunks.py before "
                         "ingesting, so removed articles cannot re-enter "
                         "the graph.")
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




