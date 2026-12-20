"""Stage 3 / PDF Phase 1: build chunk JSONL per strategy + t-SNE/UMAP plot.

Audit fixes: the embedding model is only loaded when the semantic strategy
is actually requested (fixed/sentence builds no longer block on MiniLM);
article count is validated against the expected corpus size (default 5,000,
PDF spec) so a 6,000-article file is flagged instead of silently chunked;
duplicate article/chunk IDs are hard errors; per-strategy stats (including
token_count) are written to data/chunks/chunk_stats.json. Writes are atomic.
"""
import argparse, json, sys
sys.path.insert(0, "src")
from graphrag.chunker import STRATEGIES, chunk_article, chunk_stats
from graphrag.config import SETTINGS
from graphrag.data import read_jsonl, validate_corpus, write_jsonl
from graphrag.embeddings import get_embedder

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=None, help="validate on small sample first")
    p.add_argument("--strategies", nargs="+", choices=list(STRATEGIES),
                   default=list(STRATEGIES))
    p.add_argument("--expected-articles", type=int, default=SETTINGS.corpus_size,
                   help="expected corpus size (PDF spec default 5000); "
                        "mismatch is an error unless --allow-count-mismatch")
    p.add_argument("--allow-count-mismatch", action="store_true",
                   help="chunk anyway if article count != expected (explicit override)")
    p.add_argument("--plot-method", choices=["tsne", "umap"], default="tsne")
    p.add_argument("--no-plot", action="store_true")
    args = p.parse_args()
    articles_path = SETTINGS.data_dir / "processed" / "articles.jsonl"
    if not articles_path.exists():
        sys.exit(f"ERROR: {articles_path} not found. Run scripts/download_data.py first.")
    articles = list(read_jsonl(articles_path))
    if args.limit:
        articles = articles[:args.limit]
    else:
        report = validate_corpus(articles, expected_count=args.expected_articles)
        print("corpus validation:", json.dumps(
            {k: report[k] for k in ("ok", "article_count", "expected_count",
                                    "unique_article_ids",
                                    "duplicate_abstract_count", "errors")}, indent=2))
        hard = [e for e in report["errors"]
                if args.allow_count_mismatch and "article_count" in e]
        if report["errors"] and len(hard) != len(report["errors"]):
            sys.exit("ERROR: corpus validation failed (see above). If "
                     "non-corpus records (e.g. pubmedqa/context) are mixed "
                     "into articles.jsonl, repair first: python "
                     "scripts/repair_corpus.py (dry-run), then --apply. "
                     "--allow-count-mismatch overrides a count-only "
                     "mismatch, never non-corpus sources.")
        if report["errors"]:
            print("WARNING: proceeding despite count mismatch "
                  "(--allow-count-mismatch).")
    embedder = (get_embedder(SETTINGS.embedding_model)
                if "semantic" in args.strategies else None)
    all_stats = {}
    for strategy in args.strategies:
        chunks = []
        for a in articles:
            chunks.extend(chunk_article(a, strategy, embedder,
                                        SETTINGS.chunk_token_limit))
        stats = chunk_stats(chunks)
        if stats["duplicate_chunk_ids"]:
            sys.exit(f"ERROR: {strategy} produced {stats['duplicate_chunk_ids']} "
                     "duplicate chunk_id(s); refusing to write.")
        if stats["max_chunk_tokens"] > SETTINGS.chunk_token_limit:
            sys.exit(f"ERROR: {strategy} max chunk tokens "
                     f"{stats['max_chunk_tokens']} > limit "
                     f"{SETTINGS.chunk_token_limit}; refusing to write.")
        out = SETTINGS.data_dir / "chunks" / f"chunks_{strategy}.jsonl"
        write_jsonl((c.to_dict() for c in chunks), out)
        all_stats[strategy] = stats
        print(strategy, json.dumps(stats))
    stats_path = SETTINGS.data_dir / "chunks" / "chunk_stats.json"
    stats_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.write_text(json.dumps(all_stats, indent=2), encoding="utf-8")
    print("stats:", stats_path)
    # Validation plot from semantic chunks (only when semantic was built)
    if "semantic" in args.strategies and not args.no_plot:
        sem = list(read_jsonl(SETTINGS.data_dir / "chunks" / "chunks_semantic.jsonl"))[:500]
        if len(sem) >= 3:
            from graphrag.visualization import save_cluster_plot
            embs = embedder.encode([c["text"] for c in sem])
            labels = [c.get("cluster_id") or 0 for c in sem]
            path = save_cluster_plot(embs, labels,
                                     SETTINGS.results_dir / f"semantic_clusters_{args.plot_method}.png",
                                     args.plot_method)
            print("plot:", path)




