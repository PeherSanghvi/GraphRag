import pytest
from graphrag.embeddings import cosine_similarity, validate_embedding
from graphrag.entities import Entity
from graphrag.rag_pipeline import (RAGPipeline, RetrievedChunk,
                                   deduplicate_and_rerank, validate_query)

def test_embedding_dim_and_cosine(embedder):
    v = embedder.encode(["diabetes treatment"])[0]
    assert len(v) == 384
    validate_embedding(v)
    with pytest.raises(ValueError):
        validate_embedding([0.1, 0.2])
    assert cosine_similarity(v, v) == pytest.approx(1.0)

def test_entity_normalization():
    assert Entity("  Type 2 Diabetes ", "disease").normalized().name == "type 2 diabetes"

def test_dedup_rerank_graph_bonus():
    chunks = [RetrievedChunk("c1", "a1", "t", score=0.9),
              RetrievedChunk("c1", "a1", "t", score=0.5),
              RetrievedChunk("c2", "a2", "t", score=0.0, graph_distance=2, shared_entities=4),
              RetrievedChunk("c3", "a3", "t", score=0.6)]
    ranked = deduplicate_and_rerank(chunks, top_k=3)
    assert [c.chunk_id for c in ranked] == ["c1", "c3", "c2"]
    assert ranked[-1].combined_score == pytest.approx(0.1)  # min(.05*4,.2)/2

def test_validate_query():
    assert validate_query("  does   X work? ") == "does X work?"
    with pytest.raises(ValueError):
        validate_query("   ")
    with pytest.raises(ValueError):
        validate_query("x" * 2001)

class FakeGraph:
    def vector_search(self, emb, top_k=5, strategy=None):
        return [{"chunk_id": "c1", "article_id": "a1", "text": "evidence",
                 "strategy": strategy, "score": 0.88}]
    def expand_via_entities(self, ids, limit=20):
        assert ids == ["c1"]
        return [{"chunk_id": "c2", "article_id": "a2", "text": "related",
                 "strategy": "semantic", "shared": 3}]

class FakeLLM:
    def complete(self, system, user):
        assert "untrusted" in system and "[1] evidence" in user  # short citations
        return "Answer grounded in evidence [c1]."

def test_pipeline_retrieve_generate(embedder):
    pipe = RAGPipeline(embedder=embedder, graph=FakeGraph(), llm=FakeLLM())
    chunks = pipe.retrieve("does metformin work?", top_k=5, expand_graph=True)
    assert {c.chunk_id for c in chunks} == {"c1", "c2"}
    assert next(c for c in chunks if c.chunk_id == "c2").graph_distance == 2
    result = pipe.generate("does metformin work?", chunks)
    assert result["grounded"] and result["sources"]
    empty = pipe.generate("q?", [])
    assert not empty["grounded"] and "Insufficient evidence" in empty["answer"]




