"""Stage 3 / PDF Phase 1: build chunk JSONL per strategy + t-SNE/UMAP plot."""
import argparse, json, sys
from pathlib import Path
sys.path.insert(0, "src")
from graphrag.chunker import STRATEGIES, chunk_article, chunk_stats
from graphrag.config import SETTINGS
from graphrag.data import read_jsonl, write_jsonl
from graphrag.embeddings import get_embedder

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=None, help="validate on small sample first")
    p.add_argument("--plot-method", choices=["tsne", "umap"], default="tsne")
    args = p.parse_args()
    articles = list(read_jsonl(SETTINGS.data_dir / "processed" / "articles.jsonl"))
    if args.limit:
        articles = articles[:args.limit]
    embedder = get_embedder(SETTINGS.embedding_model)
    for strategy in STRATEGIES:
        chunks = []
        for a in articles:
            chunks.extend(c.to_dict() for c in chunk_article(a, strategy, embedder))
        out = SETTINGS.data_dir / "chunks" / f"chunks_{strategy}.jsonl"
        write_jsonl(chunks, out)
        print(strategy, json.dumps(chunk_stats(
            [type("C", (), c)() if False else __import__("graphrag.chunker", fromlist=["Chunk"]).Chunk(
                c["article_id"], c["chunk_id"], c["text"], c["strategy"]) for c in chunks])))
    # Validation plot from semantic chunks of first 200 articles
    sem = list(read_jsonl(SETTINGS.data_dir / "chunks" / "chunks_semantic.jsonl"))[:500]
    if len(sem) >= 3:
        from graphrag.visualization import save_cluster_plot
        embs = embedder.encode([c["text"] for c in sem])
        labels = [c.get("cluster_id") or 0 for c in sem]
        path = save_cluster_plot(embs, labels,
                                 SETTINGS.results_dir / f"semantic_clusters_{args.plot_method}.png",
                                 args.plot_method)
        print("plot:", path)
