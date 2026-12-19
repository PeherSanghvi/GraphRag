"""Stage 6 / PDF Phase 4: 4-way evaluation (A-D), resumable. Also
--manual-10 for the PDF Phase 3 comparison (10 questions, with vs without
graph expansion).

Matching is honest text-match (scientific_papers has no PMID): the real
matched N is printed and used, never padded to the --limit target.
Outputs: results/evaluation_aggregate.json, evaluation_summary.json,
evaluation_per_question.jsonl (checkpoint) + .csv, evaluation_chart.html;
manual mode: results/manual_10_comparison.json (+ resumable .jsonl).

Examples:
  python scripts/run_evaluation.py --manual-10
  python scripts/run_evaluation.py --manual-10 --strategy sentence
  python scripts/run_evaluation.py --limit 200
  python scripts/run_evaluation.py --limit 200 --no-generate
  python scripts/run_evaluation.py --configs semantic_vector semantic_graph
Re-running resumes from the checkpoint; completed questions are not re-asked.
"""
import argparse, json, sys
sys.path.insert(0, "src")
from graphrag.chunker import STRATEGIES
from graphrag.config import SETTINGS
from graphrag.data import read_jsonl
from graphrag.evaluation import (CONFIGS, evaluate, manual_comparison,
                                 match_questions, write_evaluation_outputs)
from graphrag.rag_pipeline import RAGPipeline
from graphrag.visualization import evaluation_chart


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--limit", type=int, default=200,
                   help="target matched questions (real N reported, may be less)")
    p.add_argument("--manual-10", action="store_true")
    p.add_argument("--strategy", default="semantic",
                   choices=list(STRATEGIES) + ["all"],
                   help="manual-10 strategy (default semantic; use fixed/"
                        "sentence for an interim run, 'all' mixes strategies)")
    p.add_argument("--configs", nargs="+", default=None,
                   choices=[c["name"] for c in CONFIGS],
                   help="subset of A-D configs to run (default all four)")
    p.add_argument("--no-generate", action="store_true",
                   help="retrieval metrics only (ROUGE/BERTScore Not evaluated)")
    p.add_argument("--no-bertscore", action="store_true")
    args = p.parse_args()
    if args.limit < 1:
        p.error("--limit must be >= 1")

    articles_path = SETTINGS.data_dir / "processed" / "articles.jsonl"
    qa_path = SETTINGS.data_dir / "processed" / "pubmedqa.jsonl"
    for path, what in [(articles_path, "articles"), (qa_path, "PubMedQA")]:
        if not path.exists():
            sys.exit(f"Missing {what} file: {path}\n"
                     "Run scripts/download_data.py first.")
    articles = list(read_jsonl(articles_path))
    qa = list(read_jsonl(qa_path))
    questions, report = match_questions(
        articles, qa, limit=10 if args.manual_10 else args.limit)
    print("matching:", json.dumps(report, indent=2))
    if not questions:
        sys.exit("No matched questions — honest text-match found no overlap "
                 "between PubMedQA contexts and the corpus abstracts. Do not "
                 "fabricate mappings; see IMPLEMENTATION_STATUS.md for the "
                 "dataset-alternative decision.")
    print(f"Evaluating on {len(questions)} matched questions "
          f"(target {report['target_limit']}).")

    pipeline = RAGPipeline(SETTINGS)
    SETTINGS.results_dir.mkdir(parents=True, exist_ok=True)
    if args.manual_10:
        strategy = None if args.strategy == "all" else args.strategy
        if strategy == "semantic":
            print("NOTE: manual-10 uses semantic chunks; if semantic "
                  "ingestion has not run yet, answers will honestly report "
                  "insufficient evidence. Interim: --strategy sentence")
        rows = manual_comparison(
            pipeline, questions, strategy=strategy, top_k=5,
            checkpoint_path=SETTINGS.results_dir / "manual_10_checkpoint.jsonl")
        out = SETTINGS.results_dir / "manual_10_comparison.json"
        out.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        done = sum(1 for r in rows if r["status"] == "completed")
        print(f"manual-10: {done}/{len(rows)} completed; wrote {out}")
        return 0 if done == len(rows) else 1

    gold: dict = {}
    for strategy in STRATEGIES:
        chunk_path = SETTINGS.data_dir / "chunks" / f"chunks_{strategy}.jsonl"
        if not chunk_path.exists():
            print(f"WARNING: {chunk_path} missing — configs using {strategy} "
                  "will be Not evaluated.")
            continue
        for c in read_jsonl(chunk_path):
            gold.setdefault(c["article_id"], {}).setdefault(strategy, set()) \
                .add(c["chunk_id"])
    configs = [c for c in CONFIGS if not args.configs or c["name"] in args.configs]
    result = evaluate(
        pipeline, questions, gold,
        SETTINGS.results_dir / "evaluation_per_question.jsonl",
        configs=configs, top_k=10,
        generate_answers=not args.no_generate,
        compute_bertscore=not args.no_bertscore)
    paths = write_evaluation_outputs(result, SETTINGS.results_dir)
    print(json.dumps(result["aggregate"], indent=2))
    print("metadata:", json.dumps(result["metadata"], indent=2))
    print("wrote:", {k: str(v) for k, v in paths.items()})
    try:
        evaluation_chart(result["aggregate"]).write_html(
            SETTINGS.results_dir / "evaluation_chart.html")
        print("wrote:", SETTINGS.results_dir / "evaluation_chart.html")
    except Exception as e:
        print("chart skipped:", e)
    failed = sum(v["n_failed"] for v in result["aggregate"].values())
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
