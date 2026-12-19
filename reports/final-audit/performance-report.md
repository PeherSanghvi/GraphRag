# Performance Report (19 Dec 2026)

No benchmark was run in the audit VM; no improvement is claimed without
measurement. Measured facts only: test suite 141 passed/6 skipped in ~0.44 s
(VM); one live answer on her machine took 52.63 s end-to-end (Ollama
llama3.2:3b-fast, num_thread 8) — generation-dominated.
Code-level fixes with expected (unmeasured) effect: mtime-keyed file caches,
cache_resource pipeline (no embedder reload per question), driver context
managers, bounded subgraph/sample queries, fetch-doubling vector search,
NumPy-blocked SEMANTIC_SIMILAR (was unbounded O(n^2) pure Python, ~107M pairs
at 14,654 chunks), subprocess numpy probe (VM numpy bus-errors on import),
resumable evaluation (no repeated LLM calls). Retrieval/generation/total
latency now recorded per answer and per evaluation row for real measurement.
