# Test Report (18 Dec 2026, this VM)

## Commands actually run
```bash
python3 -m venv .venv
.venv/bin/python -m pip install -q pytest==8.3.4
.venv/bin/python -m pytest -q
# ...............ss.....  20 passed, 2 skipped in 0.13s
.venv/bin/python -m compileall -q app.py src scripts tests   # COMPILE_OK
.venv/bin/python scripts/check_environment.py                # see below
timeout 100 .venv/bin/python -m pip install -q streamlit==1.41.1  # TIMED OUT (RAM)
```

## Results: 20 passed · 0 failed · 2 skipped · live stages BLOCKED
Unit coverage: fixed/sentence/semantic chunkers (short/long/empty, limits,
provenance, unique IDs, sentence coverage), preprocessing/dedup/sampling/stats/
overlap honesty, embedding dim + cosine, entity normalisation, retrieval
dedup/rerank/graph-distance (fake graph/embedder/LLM in isolated tests only),
query validation, Recall@k/MRR/ROUGE-L vs hand-calculated values, question
matching, aggregate, decomposition parsing, GDS-rerank fallback.
Skipped (honest): live Neo4j vector index/APOC/GDS; live LLM generation.
check_environment: all heavy imports FAIL/BLOCKED in this VM (not installed —
RAM), LLM config PASS. No test was weakened to pass; no results fabricated.

## Not yet validated (needs peher's machine)
Full requirements install, MiniLM 384-d live encode, SciSpacy extraction,
dataset download counts, Neo4j ingestion/idempotency/vector search, LLM answers,
manual-10 table, 200-question evaluation, Streamlit launch/pages/screenshots,
GDS centrality on live graph.
