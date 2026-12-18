"""Stage 4 / PDF Phase 2: ingest articles+chunks+entities into Neo4j (idempotent)."""
import argparse, json, sys
sys.path.insert(0, "src")
from graphrag.chunker import STRATEGIES
from graphrag.config import SETTINGS
from graphrag.data import read_jsonl
from graphrag.embeddings import get_embedder
from graphrag.entities import SciSpacyExtractor
from graphrag.graph import GraphStore

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--strategies", nargs="+", default=list(STRATEGIES))
    p.add_argument("--similarity-threshold", type=float, default=0.85)
    p.add_argument("--skip-similar", action="store_true",
                   help="skip O(n^2) SEMANTIC_SIMILAR pass (large corpora)")
    args = p.parse_args()
    graph = GraphStore(SETTINGS)
    print("ping:", graph.ping(), "plugins:", graph.plugin_status())
    graph.create_schema()
    articles = list(read_jsonl(SETTINGS.data_dir / "processed" / "articles.jsonl"))
    print("articles ingested:", graph.ingest_articles(articles))
    embedder, extractor = get_embedder(SETTINGS.embedding_model), SciSpacyExtractor()
    for strategy in args.strategies:
        chunks = list(read_jsonl(SETTINGS.data_dir / "chunks" / f"chunks_{strategy}.jsonl"))
        embeddings, entities = [], []
        for i in range(0, len(chunks), 64):
            batch = chunks[i:i + 64]
            embeddings.extend(embedder.encode([c["text"] for c in batch]))
            entities.extend(extractor.extract_batch([c["text"] for c in batch]))
        print(strategy, "chunks ingested:", graph.ingest_chunks(chunks, embeddings, entities))
        if not args.skip_similar:
            print(strategy, "SEMANTIC_SIMILAR edges:",
                  graph.create_semantic_similar(chunks, embeddings, args.similarity_threshold))
    print("graph stats:", json.dumps(graph.stats()))
    graph.close()
