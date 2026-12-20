"""2026-12-19 overhaul regressions: speed options, streaming, evidence
threshold, PubMedQA-context evaluation (real N>0), 4-page nav."""
import hashlib
import json

from graphrag.config import Settings
from graphrag.eval_context import (ContextIndexPipeline, build_context_corpus,
                                   evaluate_context)
from graphrag.llm import LLMClient
from graphrag.rag_pipeline import RAGPipeline, RetrievedChunk


class HashEmbedder:
    """Deterministic bag-of-words embedder (384-d) for offline tests."""
    def encode(self, texts):
        out = []
        for text in texts:
            vec = [0.0] * 384
            for word in str(text).lower().split():
                vec[int(hashlib.md5(word.encode()).hexdigest(), 16) % 384] += 1.0
            norm = sum(v * v for v in vec) ** 0.5 or 1.0
            out.append([v / norm for v in vec])
        return out


class FakeLLM:
    def complete(self, system, user):
        return "Answer from evidence [1]."


QA = [
    {"pubid": "1", "question": "Does metformin help diabetes?",
     "context": "Metformin improves glucose control in type 2 diabetes "
                "patients. The trial showed lower HbA1c with metformin.",
     "long_answer": "Yes, metformin improves glucose control.",
     "meshes": ["metformin", "diabetes"]},
    {"pubid": "2", "question": "Does aspirin prevent stroke?",
     "context": "Aspirin reduced stroke risk in the cohort study of "
                "elderly patients taking daily aspirin.",
     "long_answer": "Aspirin reduced stroke risk.", "meshes": ["aspirin"]},
    {"pubid": "3", "question": "Is vitamin D good for bones?",
     "context": "Vitamin D supplementation improved bone density in "
                "adults with deficiency over twelve months.",
     "long_answer": "Vitamin D improved bone density.",
     "meshes": ["vitamin d"]},
    {"pubid": "3", "question": "duplicate", "context": "duplicate context",
     "long_answer": "", "meshes": []},
    {"pubid": "4", "question": "", "context": "no question",
     "long_answer": "", "meshes": []},
]


def test_context_corpus_real_matched_n():
    questions, articles, report = build_context_corpus(QA)
    assert report["matched"] == 3 and len(articles) == 3
    assert report["duplicates_skipped"] == 1
    assert report["skipped_missing_fields"] == 1
    assert questions[0]["gold_article_id"] == "pubmedqa::1"
    assert questions[0]["match_method"] == "pubmedqa_context"


def test_context_pipeline_retrieval_and_graph_expansion():
    _, articles, _ = build_context_corpus(QA)
    pipe = ContextIndexPipeline(articles, HashEmbedder(), llm=FakeLLM())
    assert pipe.entity_source == "pubmedqa_mesh_terms"
    hits = pipe.retrieve("metformin diabetes glucose", top_k=2,
                         expand_graph=False, strategy="semantic")
    assert hits and hits[0].article_id == "pubmedqa::1"
    expanded = pipe.retrieve("metformin diabetes glucose", top_k=3,
                             expand_graph=True, strategy="semantic")
    assert expanded  # expansion never empties a working retrieval
    gold = pipe.gold_chunks_by_article()
    assert set(gold) == {"pubmedqa::1", "pubmedqa::2", "pubmedqa::3"}
    assert all(gold[a][s] for a in gold for s in
               ("fixed", "sentence", "semantic"))


def test_evaluate_context_writes_real_scores(tmp_path):
    result = evaluate_context(QA, HashEmbedder(), llm=FakeLLM(),
                              results_dir=tmp_path, limit=3,
                              generate_limit=2, compute_bertscore=False)
    agg = result["aggregate"]
    assert set(agg) == {"fixed_vector", "sentence_vector",
                        "semantic_vector", "semantic_graph"}
    for values in agg.values():
        assert values["n"] == 3                      # retrieval N
        assert values["n_generate"] == 2             # generation N
        assert values["recall@5"] is not None        # real score, not None/0-pad
        assert values["rouge_l"] is not None
    assert result["metadata"]["mode"] == "pubmedqa_context"
    assert (tmp_path / "evaluation_aggregate.json").exists()
    assert (tmp_path / "evaluation_per_question.jsonl").exists()
    assert (tmp_path / "evaluation_per_question.csv").exists()
    # Resumable: second run reuses checkpoints, same aggregate.
    again = evaluate_context(QA, HashEmbedder(), llm=FakeLLM(),
                             results_dir=tmp_path, limit=3,
                             generate_limit=2, compute_bertscore=False)
    assert again["aggregate"]["semantic_graph"]["recall@5"] == \
        agg["semantic_graph"]["recall@5"]


def test_ollama_payload_speed_options(monkeypatch):
    captured = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return json.dumps(
                {"message": {"content": "ok"}}).encode()

    def fake_urlopen(req, timeout=None):
        captured["payload"] = json.loads(req.data.decode())
        return FakeResponse()

    monkeypatch.setattr("graphrag.llm.urllib.request.urlopen", fake_urlopen)
    client = LLMClient(Settings(llm_provider="ollama",
                                ollama_model="llama3.2:3b-fast"))
    assert client.complete("sys", "user") == "ok"
    payload = captured["payload"]
    assert payload["options"]["num_predict"] == 350
    assert payload["options"]["temperature"] == 0.1
    assert payload["keep_alive"] == "30m"
    assert payload["stream"] is False


def test_generate_stream_yields_tokens_then_result():
    class StreamingLLM:
        def stream_complete(self, system, user):
            yield "Metformin "
            yield "helps [1]."

    pipe = RAGPipeline(embedder=HashEmbedder(), graph=object(),
                       llm=StreamingLLM())
    chunks = [RetrievedChunk("c1", "a1", "evidence", score=0.5,
                             combined_score=0.5)]
    events = list(pipe.generate_stream("q?", chunks))
    assert [k for k, _ in events] == ["token", "token", "result"]
    result = events[-1][1]
    assert result["answer"] == "Metformin helps [1]."
    assert result["grounded"] and result["citations"] == ["c1"]


def test_default_top_k_is_fast():
    assert Settings().top_k == 4




