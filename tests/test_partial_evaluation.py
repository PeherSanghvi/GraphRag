"""2026-12-20 regressions: partial evaluation scores must be visible.

Peher's screenshot showed Model Evaluation stuck on "Not evaluated yet"
while evaluation had real completed work in the checkpoint files, because
the UI read only the final aggregate/per-question files (written at the
very end) and never the retrieval/generation checkpoints. Also: sidebar
was mostly empty dark space; stat cards must be uniform equal-size.
"""
import json
from pathlib import Path

from graphrag.eval_context import evaluate_context
from graphrag.status import dedupe_eval_rows, merge_partial_evaluation
from tests.test_overhaul import QA, FakeLLM, HashEmbedder

ROOT = Path(__file__).resolve().parents[1]

RET = [{"config": "fixed_vector", "pubid": str(i), "status": "completed",
        "recall@5": 1.0, "recall@10": 1.0, "mrr": 0.5,
        "rouge_l": None, "bertscore_f1": None} for i in range(4)]
GEN = [{"config": "fixed_vector", "pubid": "0", "status": "completed",
        "recall@5": 1.0, "recall@10": 1.0, "mrr": 1.0, "answer": "a",
        "rouge_l": 0.4, "bertscore_f1": 0.9},
       {"config": "fixed_vector", "pubid": "1", "status": "completed",
        "recall@5": 0.0, "recall@10": 1.0, "mrr": 0.5, "answer": "b",
        "rouge_l": 0.2, "bertscore_f1": None}]


def test_merge_partial_shows_real_scores_and_pending_bertscore():
    configs, rows, progress = merge_partial_evaluation(RET, GEN)
    cfg = configs["fixed_vector"]
    assert cfg["n"] == 4                      # retrieval N from checkpoint
    assert cfg["recall@5"] == 1.0 and cfg["mrr"] == 0.5
    assert cfg["n_generate"] == 2             # generation N separate
    assert cfg["rouge_l"] == 0.3              # completed generations only
    assert cfg["bertscore_f1"] == 0.9         # F1 over scored rows only
    assert cfg["metric_counts"]["bertscore_f1"] == 1
    assert progress["retrieval_rows"] == 4
    assert progress["generation_rows"] == 2
    assert progress["bertscore_scored"] == 1
    assert rows == GEN


def test_merge_partial_empty_and_retrieval_only():
    assert merge_partial_evaluation([], []) == ({}, [], {})
    configs, rows, _ = merge_partial_evaluation(RET, [])
    assert configs["fixed_vector"]["rouge_l"] is None      # not faked
    assert configs["fixed_vector"]["bertscore_f1"] is None
    assert configs["fixed_vector"]["n_generate"] == 0
    assert rows == RET


def test_dedupe_last_checkpoint_row_wins():
    rows = RET + [{**RET[0], "recall@5": 0.0}]
    deduped = dedupe_eval_rows(rows)
    assert len(deduped) == 4
    assert [r for r in deduped if r["pubid"] == "0"][0]["recall@5"] == 0.0


def test_evaluate_context_writes_partial_aggregate_mid_run(tmp_path):
    seen = {}

    class CheckingLLM(FakeLLM):
        def complete(self, system, user):
            agg_path = tmp_path / "evaluation_aggregate.json"
            if agg_path.exists() and "partial" not in seen:
                seen["partial"] = json.loads(
                    agg_path.read_text(encoding="utf-8"))
            return super().complete(system, user)

    result = evaluate_context(QA, HashEmbedder(), llm=CheckingLLM(),
                              results_dir=tmp_path, limit=3,
                              generate_limit=2, compute_bertscore=False)
    # Aggregate existed (real retrieval scores) before generation finished.
    assert seen["partial"]["semantic_graph"]["recall@5"] is not None
    assert result["aggregate"]["semantic_graph"]["rouge_l"] is not None


def test_app_reads_checkpoints_and_labels_partial():
    source = (ROOT / "app.py").read_text(encoding="utf-8")
    assert "evaluation_retrieval_checkpoint.jsonl" in source
    assert "evaluation_generation_checkpoint.jsonl" in source
    assert "merge_partial_evaluation" in source
    assert "Partial results" in source
    assert "BERTScore F1" in source  # PDF Phase 4 metric, shown by name


def test_sidebar_uniform_stat_cards():
    source = (ROOT / "app.py").read_text(encoding="utf-8")
    assert ".sidebar-card {" in source
    assert "height:2.6rem" in source          # same rhythm as nav rows
    for label in ("Papers", "Chunks", "Entities", "Relationships",
                  "Neo4j", "LLM"):
        assert f'stat_card("{label}"' in source
    assert source.count('stat_card("') == 6   # equal-size cards only



