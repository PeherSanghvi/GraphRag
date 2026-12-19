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

## Update — 18 Dec 2026 night (UX fixes after localhost video)
```bash
.venv/bin/python -m pytest -q        # 30 passed, 2 skipped
.venv/bin/python -m compileall -q app.py src scripts tests   # COMPILE_OK
```
New coverage (tests/test_status.py, 10 tests): setup-status stages incl. the
exact video case (6,000 abstracts, counts 0 → ingestion_pending + ingest
command), page-guide completeness, Ollama unreachable/model-missing/present
status, OpenAI status without key leakage, retrieval defaulting to all
ingested strategies, no-chunk answer explaining ingestion.
Live evidence (peher's machine, video): UI + Neo4j/APOC/GDS verified;
ingestion/evaluation/LLM answers still pending there — not claimed here.

## Update — 19 Dec 2026 (full QA audit)
```bash
.venv/bin/python -m pytest -q        # 141 passed, 6 skipped, 0 failed
.venv/bin/python -m compileall -q app.py src scripts tests   # COMPILE_OK
.venv/bin/python scripts/check_environment.py --quick        # exits 1 honestly in VM
```
New audit tests: test_audit_data.py (74), test_audit_pipeline.py (24),
test_audit_ui.py (13 passed/4 env-skipped). Skips: live Neo4j/LLM and
pyvis/plotly/numpy/Streamlit unavailable/broken in VM venv. See
QA_AUDIT_CHECKLIST.md and reports/final-audit/final-test-report.md.

## Update — 19 Dec 2026 (corpus repair)
```bash
.venv/bin/python -m pytest -q        # 160 passed, 6 skipped, 0 failed
```
New: test_repair_corpus.py (12) — mixed-source dry-run/apply/idempotent/
refusals, validation root-cause message, stale-chunk detection, graph-reset
confirmation guard (fake Cypher), repair CLI dry-run→apply. Live repair/
rebuild on peher's machine still pending — not claimed here.
