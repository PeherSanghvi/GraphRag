import pytest
from graphrag.evaluation import (aggregate, match_questions, recall_at_k,
                                 reciprocal_rank, rouge_l)
from graphrag.optimization import is_complex, parse_subquestions, gds_rerank
from graphrag.rag_pipeline import RetrievedChunk

def test_metrics_hand_calculated():
    retrieved, gold = ["c9", "c1", "c2", "c3", "c4", "c5"], {"c1", "c5", "c7"}
    assert recall_at_k(retrieved, gold, 5) == pytest.approx(1 / 3)
    assert recall_at_k(retrieved, gold, 10) == pytest.approx(2 / 3)
    assert reciprocal_rank(retrieved, gold) == pytest.approx(0.5)
    assert reciprocal_rank(retrieved, {"zz"}) == 0.0
    assert recall_at_k(retrieved, set(), 5) == 0.0

def test_rouge_l():
    assert rouge_l("metformin improves glycemic control",
                   "metformin improves glycemic control") == pytest.approx(1.0)
    assert rouge_l("completely different words", "metformin improves control") < 0.5
    assert rouge_l("", "anything") == 0.0

def test_match_questions_honest():
    articles = [{"article_id": "sp_1", "abstract": "Background context text here. " * 5}]
    qa = [{"pubid": "111", "question": "q?", "context": "Background context text here.",
           "long_answer": "a"},
          {"pubid": "222", "question": "q2?", "context": "absent context " * 20,
           "long_answer": "b"}]
    matched, report = match_questions(articles, qa)
    assert len(matched) == 1 and matched[0]["gold_article_id"] == "sp_1"
    assert report["matched"] == 1

def test_aggregate():
    rows = [{"config": "semantic_graph", "recall@5": 0.5, "recall@10": 1.0,
             "mrr": 0.5, "rouge_l": None, "bertscore_f1": None,
             "retrieval_latency_s": 0.1}]
    agg = aggregate(rows)["semantic_graph"]
    assert agg["recall@5"] == 0.5 and agg["rouge_l"] is None

def test_decomposition_parsing():
    assert parse_subquestions('["What is X?", "How does Y work?"]', "orig") == \
        ["What is X?", "How does Y work?"]
    assert parse_subquestions("1. First sub question here\n2. Second sub question here",
                              "orig")[0].startswith("First")
    assert parse_subquestions("garbage", "original question?") == ["original question?"]
    assert is_complex("How does metformin compare versus insulin for diabetes outcomes?")
    assert not is_complex("Does metformin work?")

def test_gds_rerank_fallback_without_gds():
    class BrokenGraph:
        def run(self, *a, **k):
            raise RuntimeError("gds not installed")
    chunks = [RetrievedChunk("c1", "a1", "t", combined_score=0.9),
              RetrievedChunk("c2", "a2", "t", combined_score=0.5)]
    assert [c.chunk_id for c in gds_rerank(BrokenGraph(), chunks)] == ["c1", "c2"]
    assert gds_rerank(BrokenGraph(), []) == []




