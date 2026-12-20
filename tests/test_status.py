"""Empty-state / setup-status logic + honest LLM status (isolated, no live services)."""
import io, json
import graphrag.llm as llm_mod
from graphrag.config import Settings
from graphrag.llm import LLMClient
from graphrag.rag_pipeline import RAGPipeline
from graphrag.status import (PAGE_GUIDE, INGEST_COMMAND, setup_status)

PAGES = ["Research Assistant", "Knowledge Graph", "Semantic Chunking",
         "Model Evaluation"]  # 4 PDF-required pages (2026-12-19 simplification)

def test_page_guide_covers_all_pages():
    assert sorted(PAGE_GUIDE) == sorted(PAGES)
    assert all(len(v) > 40 for v in PAGE_GUIDE.values())

def test_no_articles_stage():
    s = setup_status(0, None)
    assert s["stage"] == "no_articles" and not s["ready"]
    assert "download_data.py" in s["next_command"]

def test_neo4j_unreachable_stage():
    s = setup_status(6000, None)
    assert s["stage"] == "neo4j_unreachable"
    assert s["next_command"] == "docker compose up -d"

def test_ingestion_pending_is_the_video_case():
    # peher's localhost video: 6,000 abstracts, Neo4j connected, counts all 0
    s = setup_status(6000, {"articles": 0, "chunks": 0, "entities": 0,
                            "relationships": 0})
    assert s["stage"] == "ingestion_pending" and not s["ready"]
    assert s["next_command"] == INGEST_COMMAND
    assert "insufficient evidence" in s["message"]

def test_partial_and_ready_stages():
    partial = setup_status(6000, {"chunks": 100, "entities": 0, "relationships": 5})
    assert partial["stage"] == "ingestion_partial"
    ready = setup_status(6000, {"chunks": 100, "entities": 50, "relationships": 200})
    assert ready["ready"] and ready["next_command"] is None

def test_ollama_status_unreachable_is_honest(monkeypatch):
    def boom(*a, **k):
        raise OSError("connection refused")
    monkeypatch.setattr(llm_mod.urllib.request, "urlopen", boom)
    s = LLMClient(Settings(llm_provider="ollama")).status()
    assert s["reachable"] is False and s["configured"] is False
    assert "ollama serve" in s["guidance"]

def test_ollama_status_model_missing_and_present(monkeypatch):
    def fake(models):
        def _open(req, timeout=None):
            return io.BytesIO(json.dumps({"models": models}).encode())
        return _open
    monkeypatch.setattr(llm_mod.urllib.request, "urlopen", fake([]))
    s = LLMClient(Settings(llm_provider="ollama", ollama_model="llama3.1")).status()
    assert s["reachable"] is True and s["model_present"] is False
    assert "ollama pull llama3.1" in s["guidance"]
    monkeypatch.setattr(llm_mod.urllib.request, "urlopen",
                        fake([{"name": "llama3.1:latest"}]))
    s = LLMClient(Settings(llm_provider="ollama", ollama_model="llama3.1")).status()
    assert s["configured"] is True and s["model_present"] is True

def test_openai_status_never_leaks_key():
    s = LLMClient(Settings(llm_provider="openai", openai_api_key="")).status()
    assert s["configured"] is False and ".env" in s["guidance"]
    s = LLMClient(Settings(llm_provider="openai",
                           openai_api_key="dummy-not-a-real-key")).status()
    assert s["configured"] is True
    assert "dummy-not-a-real-key" not in json.dumps(s)

def test_retrieve_defaults_to_all_strategies(embedder):
    """Fast path: fixed/sentence ingestion must be searchable before semantic."""
    seen = {}
    class FakeGraph:
        def vector_search(self, emb, top_k=5, strategy=None):
            seen["strategy"] = strategy
            return [{"chunk_id": "a:fixed:0", "article_id": "a", "text": "t",
                     "strategy": "fixed", "score": 0.9}]
        def expand_via_entities(self, ids, limit=20):
            return []
    pipe = RAGPipeline(Settings(), embedder=embedder, graph=FakeGraph(),
                       llm=LLMClient(Settings()))
    chunks = pipe.retrieve("does metformin work?", top_k=5, expand_graph=True)
    assert seen["strategy"] is None
    assert chunks and chunks[0].strategy == "fixed"

def test_generate_no_chunks_explains_ingestion():
    pipe = RAGPipeline.__new__(RAGPipeline)
    out = pipe.generate("does metformin work?", [])
    assert out["grounded"] is False and out["sources"] == []
    assert "ingest_graph.py" in out["answer"]

def test_corpus_graph_mismatch_stage():
    # Repaired 5,000 corpus vs stale pre-repair graph (6,000 articles).
    s = setup_status(5000, {"articles": 6000, "chunks": 28285,
                            "entities": 87243, "relationships": 603251})
    assert s["stage"] == "corpus_graph_mismatch" and not s["ready"]
    assert "6,000" in s["message"] and "5,000" in s["message"]
    assert "build_chunks.py" in s["next_command"]
    # Matching counts stay ready; empty graph stays ingestion_pending.
    ok = setup_status(5000, {"articles": 5000, "chunks": 10,
                             "entities": 5, "relationships": 20})
    assert ok["ready"]




