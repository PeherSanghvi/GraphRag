"""Stage 1 validation: imports, Neo4j/APOC/GDS, MiniLM dim, SciSpacy, Streamlit."""
import sys
sys.path.insert(0, "src")
from graphrag.config import SETTINGS

def check(name, fn):
    try:
        print(f"[PASS] {name}: {fn()}")
        return True
    except Exception as e:
        print(f"[FAIL/BLOCKED] {name}: {type(e).__name__}: {e}")
        return False

if __name__ == "__main__":
    import platform
    print(f"Python {platform.python_version()} on {platform.system()}")
    for mod in ["streamlit", "neo4j", "sentence_transformers", "sklearn",
                "matplotlib", "plotly", "pyvis", "networkx", "datasets",
                "rouge_score", "bert_score"]:
        check(f"import {mod}", lambda m=mod: __import__(m).__name__)
    def minilm():
        from graphrag.embeddings import get_embedder
        v = get_embedder(SETTINGS.embedding_model).encode(["test abstract"])[0]
        assert len(v) == 384, len(v)
        return "384-dim embedding OK"
    check("MiniLM embedding", minilm)
    def scispacy():
        from graphrag.entities import SciSpacyExtractor
        ents = SciSpacyExtractor().extract("Metformin treats type 2 diabetes mellitus.")
        return [e.name for e in ents]
    check("SciSpacy entities", scispacy)
    def neo4j():
        from graphrag.graph import GraphStore
        g = GraphStore(SETTINGS)
        return {**g.ping(), **g.plugin_status()}
    check("Neo4j + APOC/GDS", neo4j)
    def llm():
        from graphrag.llm import LLMClient
        return LLMClient(SETTINGS).status()
    check("LLM config", llm)
