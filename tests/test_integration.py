"""Live integration tests: skipped honestly when Neo4j/LLM unavailable."""
import os
import pytest

pytestmark = pytest.mark.integration

def _neo4j_available():
    if not os.getenv("NEO4J_PASSWORD"):
        return False
    try:
        from graphrag.graph import GraphStore
        GraphStore().ping()
        return True
    except Exception:
        return False

@pytest.mark.skipif(not _neo4j_available(),
                    reason="Neo4j not available in this environment (no Docker/credentials)")
def test_neo4j_vector_index_and_plugins():
    from graphrag.graph import GraphStore
    g = GraphStore()
    g.create_schema()
    assert g.plugin_status() == {"apoc": True, "gds": True}
    rows = g.run("SHOW VECTOR INDEXES YIELD name RETURN name")
    assert any(r["name"] == "chunk_embedding" for r in rows)

@pytest.mark.skipif(not (os.getenv("OPENAI_API_KEY") or os.getenv("OLLAMA_MODEL")),
                    reason="No LLM credentials/endpoint configured")
def test_llm_generation():
    from graphrag.llm import LLMClient
    assert LLMClient().complete("Reply briefly.", "Say OK.")




