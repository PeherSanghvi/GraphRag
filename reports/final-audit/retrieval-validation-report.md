# Retrieval Validation Report (19 Dec 2026)

Pipeline: validate query -> MiniLM embedding -> Neo4j vector search (fetch
doubling, true cosine scores) -> entity expansion depth<=2 (strategy-filtered,
hub guard) -> dedup merging evidence -> rerank similarity+graph bonus ->
grounded generation with validated [chunk_id] citations; best score <0.10 ->
insufficient evidence, LLM not called. Traditional vs GraphRAG genuinely
differ (audit fixed graph chunks scoring 0, which made expansion dead code).
Decomposition + GDS rerank toggles wired with applied/reason status.

Live evidence: one cited answer on her machine (metformin question, 52.63 s,
Ollama llama3.2:3b-fast, green banner screenshot-verified). The 10 audit
questions + 10 PubMedQA questions: BLOCKED in VM (no Neo4j/Ollama) — run
manual-10 locally (commands in remaining-limitations.md). No answers fabricated.
