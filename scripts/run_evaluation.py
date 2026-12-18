"""Stage 6 / PDF Phase 4: 4-way evaluation, resumable. Also --manual-10 for
PDF Phase 3 comparison table (10 questions, with vs without graph expansion)."""
import argparse, json, sys
sys.path.insert(0, "src")
from graphrag.chunker import STRATEGIES
from graphrag.config import SETTINGS
from graphrag.data import read_jsonl
from graphrag.evaluation import evaluate, match_questions
from graphrag.rag_pipeline import RAGPipeline
from graphrag.visualization import evaluation_chart

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=200)
    p.add_argument("--manual-10", action="store_true")
    p.add_argument("--no-generate", action="store_true", help="retrieval metrics only")
    args = p.parse_args()
    articles = list(read_jsonl(SETTINGS.data_dir / "processed" / "articles.jsonl"))
    qa = list(read_jsonl(SETTINGS.data_dir / "processed" / "pubmedqa.jsonl"))
    questions, report = match_questions(articles, qa, limit=10 if args.manual_10 else args.limit)
    print("matching:", json.dumps(report))
    if not questions:
        sys.exit("No matched questions — see dataset overlap limitation in "
                 "IMPLEMENTATION_STATUS.md. Do not fabricate mappings.")
    gold: dict = {}
    for strategy in STRATEGIES:
        for c in read_jsonl(SETTINGS.data_dir / "chunks" / f"chunks_{strategy}.jsonl"):
            gold.setdefault(c["article_id"], {}).setdefault(strategy, set()).add(c["chunk_id"])
    pipeline = RAGPipeline(SETTINGS)
    if args.manual_10:
        rows = []
        for q in questions:
            row = {"pubid": q["pubid"], "question": q["question"],
                   "long_answer": q["long_answer"]}
            for label, expand in [("without_graph", False), ("with_graph", True)]:
                res = pipeline.answer(q["question"], top_k=5, expand_graph=expand)
                row[label] = {"answer": res["answer"],
                              "sources": [s["chunk_id"] for s in res["sources"]]}
            rows.append(row)
        out = SETTINGS.results_dir / "manual_10_comparison.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rows, indent=2))
        print("wrote", out)
    else:
        result = evaluate(pipeline, questions, gold,
                          SETTINGS.results_dir / "evaluation_per_question.jsonl",
                          generate_answers=not args.no_generate)
        agg_path = SETTINGS.results_dir / "evaluation_aggregate.json"
        agg_path.write_text(json.dumps(result["aggregate"], indent=2))
        print(json.dumps(result["aggregate"], indent=2))
        try:
            evaluation_chart(result["aggregate"]).write_html(
                SETTINGS.results_dir / "evaluation_chart.html")
        except Exception as e:
            print("chart skipped:", e)
