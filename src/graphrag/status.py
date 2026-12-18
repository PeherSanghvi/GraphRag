"""First-run setup status + plain-language page guide.

Pure logic (no Streamlit/Neo4j imports) so the empty-state behaviour is
unit-testable. The UI uses this to explain *why* a page is empty and the
exact next command, instead of looking broken.
"""
from __future__ import annotations

DOWNLOAD_COMMAND = "python scripts/download_data.py --corpus-size 5000"
CHUNK_COMMAND = "python scripts/build_chunks.py"
# Fast path: fixed+sentence chunks are built first; semantic can follow later.
INGEST_COMMAND = ("python scripts/ingest_graph.py "
                  "--strategies fixed sentence --skip-similar")
INGEST_SEMANTIC_COMMAND = "python scripts/ingest_graph.py --strategies semantic"
EVALUATION_COMMAND = "python scripts/run_evaluation.py --manual-10"
DOCKER_COMMAND = "docker compose up -d"
APP_COMMAND = "streamlit run app.py"

PAGE_GUIDE = {
    "Research Assistant": (
        "Ask a biomedical question here. The app searches the research "
        "papers, follows graph connections, and answers with citations. "
        "Needs: chunks ingested into Neo4j + an LLM (Ollama or OpenAI)."),
    "Knowledge Graph": (
        "See the graph itself: papers, text chunks and medical entities "
        "connected together. Search an entity (e.g. diabetes) to explore. "
        "Empty until ingestion has run."),
    "Research Library": (
        "Browse and search the downloaded PubMed abstracts. This page works "
        "as soon as the dataset is downloaded — no graph needed."),
    "Semantic Chunking": (
        "Compare the 3 ways abstracts are split into chunks: fixed, "
        "sentence and semantic, with the t-SNE cluster plot."),
    "Model Evaluation": (
        "Quality scores (Recall@5/10, MRR, ROUGE-L, BERTScore). Shows "
        "'Not evaluated' until the evaluation script has run — scores are "
        "never made up."),
    "RAG Comparison": (
        "Same question, two answers side by side: Traditional RAG (vector "
        "search only) vs GraphRAG (vector search + graph expansion)."),
    "Configuration": (
        "Settings and health checks: Neo4j connection, APOC/GDS plugins, "
        "LLM provider, top-k and graph options. Check here first if "
        "something looks wrong."),
}

HOW_TO_USE = [
    ("1. Start Neo4j", f"{DOCKER_COMMAND}  (then check Configuration page: connected, APOC+GDS true)"),
    ("2. Download papers", DOWNLOAD_COMMAND),
    ("3. Build chunks", CHUNK_COMMAND),
    ("4. Ingest into the graph", INGEST_COMMAND),
    ("5. Ask questions", "Open Research Assistant and ask — answers cite the chunks used."),
    ("6. Later, when ready",
     f"Semantic chunks: {INGEST_SEMANTIC_COMMAND} · Evaluation: {EVALUATION_COMMAND}"),
]


def setup_status(article_count: int, stats: dict | None) -> dict:
    """Describe pipeline readiness from local article count + Neo4j stats.

    stats=None means Neo4j could not be reached. Returns stage/ready/title/
    message/next_command; the UI renders these verbatim.
    """
    if not article_count:
        return {"stage": "no_articles", "ready": False,
                "title": "Step 1 pending: no papers downloaded yet",
                "message": ("The Research Library is empty because the dataset "
                            "has not been downloaded on this machine yet. "
                            "Nothing is broken — run the download, then build "
                            "chunks and ingest them."),
                "next_command": DOWNLOAD_COMMAND}
    if stats is None:
        return {"stage": "neo4j_unreachable", "ready": False,
                "title": "Neo4j is not reachable",
                "message": (f"{article_count:,} abstracts are downloaded, but the "
                            "app cannot connect to Neo4j, so the graph pages and "
                            "answers cannot work yet. Start Neo4j, then refresh."),
                "next_command": DOCKER_COMMAND}
    chunks = int(stats.get("chunks") or 0)
    entities = int(stats.get("entities") or 0)
    relationships = int(stats.get("relationships") or 0)
    if chunks == 0:
        return {"stage": "ingestion_pending", "ready": False,
                "title": "Papers are loaded — graph ingestion has not run yet",
                "message": (f"{article_count:,} abstracts are downloaded and Neo4j "
                            "is connected, but Chunks / Entities / Relationships "
                            "are 0 because ingestion has not run on this machine. "
                            "That is why the Knowledge Graph is empty and answers "
                            "say 'insufficient evidence'. Run ingestion (fixed + "
                            "sentence first for speed; semantic can be ingested "
                            "later), then refresh this page."),
                "next_command": INGEST_COMMAND}
    if entities == 0 or relationships == 0:
        return {"stage": "ingestion_partial", "ready": False,
                "title": "Ingestion is only partly done",
                "message": (f"{chunks:,} chunks are in Neo4j, but entities="
                            f"{entities:,} and relationships={relationships:,}. "
                            "Re-run ingestion so entities and relationships are "
                            "created, then refresh."),
                "next_command": INGEST_COMMAND}
    return {"stage": "ready", "ready": True,
            "title": "Graph is ready",
            "message": (f"{chunks:,} chunks, {entities:,} entities and "
                        f"{relationships:,} relationships are in Neo4j. "
                        "Research Assistant and Knowledge Graph should work now."),
            "next_command": None}
