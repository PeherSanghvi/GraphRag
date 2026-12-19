# Project Checklist — PDF phases × master-prompt stages
Status: PENDING / IN_PROGRESS / PASSED / FAILED / BLOCKED
(PASSED = implemented + validated here; BLOCKED = needs peher's machine/credentials/decision)

## PDF Phase 1 / Stage 3 — Semantic chunking
- [x] PASSED chunker.py: fixed 100-token no overlap
- [x] PASSED sentence-boundary merge to token limit
- [x] PASSED semantic clustering (MiniLM + HDBSCAN/Agglomerative + fallback), noise/short handling
- [x] PASSED JSONL article_id/chunk_id/text/strategy; provenance + ordering
- [x] PASSED t-SNE/UMAP visualisation code (Plotly + Matplotlib)
- [x] PASSED run on real abstracts on peher's machine (6,000 abstracts, t-SNE plot seen live 18 Dec 2026)

## PDF Phase 2 / Stage 4 — Neo4j knowledge graph
- [x] PASSED schema Article/Chunk/Entity, HAS_CHUNK/MENTIONS/SEMANTIC_SIMILAR >0.85
- [x] PASSED constraints/indexes, vector index chunk_embedding 384 cosine
- [x] PASSED UNWIND batch idempotent ingestion via Neo4j Python driver
- [x] PASSED docker-compose Neo4j + APOC + GDS (ports 7474/7687)
- [x] PASSED live fixed+sentence ingestion on peher's machine 19 Dec 2026 (6,000/28,285/87,243/603,251, green banner, cited answer)
- [ ] BLOCKED semantic ingestion + SEMANTIC_SIMILAR edges + live integrity validation
- [x] PASSED real counts reported honestly (28,285 chunks/87,243 entities; indicative PDF targets not forced)
- [ ] BLOCKED corpus 6,000 vs PDF 5,000 decision/rebuild (explained in QA_AUDIT_CHECKLIST.md)

## PDF Phase 3 / Stage 5 — Retrieval & generation
- [x] PASSED rag_pipeline.py retrieve(query, top_k=5, expand_graph=True) + generate()
- [x] PASSED entity expansion depth ≤2, dedup, vector+graph rerank, citations, insufficient-evidence
- [x] PASSED OpenAI + Ollama providers, error handling, untrusted-context guard
- [ ] BLOCKED manual 10-question with/without graph comparison table (needs Neo4j + LLM choice)

## PDF Phase 4 / Stage 6 — Evaluation
- [x] PASSED Recall@5/10, MRR, ROUGE-L, BERTScore code; 4-way comparison; resumable; charts
- [x] PASSED metrics validated vs hand-calculated examples (unit tests)
- [ ] BLOCKED ~200 matched questions run (dataset ID-overlap impossible as specified — see status doc; needs peher decision)
- [ ] BLOCKED evaluation notebook/report with real metrics (notebook scaffold provided)

## PDF Phase 5 / Stages 7–8 — Optimisation & UI
- [x] PASSED query decomposition (complexity detection, LLM split, merge/dedup)
- [x] PASSED GDS PageRank/Betweenness rerank + projection cleanup + fallback
- [x] PASSED 7-page Streamlit UI per design system, all controls wired, real/empty/error states
- [x] PASSED live UI verified on peher's localhost:8501 via screen video 18 Dec 2026 (7 pages, 6,000 abstracts, t-SNE); empty-state/setup-guide fixes added after
- [x] PASSED README architecture/design/learnings; push-ready repo (no push — awaiting repo URL/connection)

## Stage 1 — Setup
- [x] PASSED structure, pinned requirements, .env.example, .gitignore, settings, docs
- [ ] BLOCKED full dependency install + MiniLM/SciSpacy load test (RAM; SciSpacy/nmslib py3.12 risk documented)
## Stage 2 — Datasets
- [x] PASSED download/preprocess/stats/overlap code; schemas verified from HF cards
- [ ] BLOCKED actual 5,000-abstract + PubMedQA download (multi-GB / RAM in this VM)
## Stage 9 — E2E QA
- [x] PASSED unit tests 141 passed / 6 skipped after 19 Dec 2026 QA audit (baseline 30/2), compile-all, edge cases
- [ ] BLOCKED live integration/E2E (Neo4j/LLM/UI) — 2 integration tests skip honestly
## Stage 10 — Delivery
- [x] PASSED docs, notebook scaffold, git-init ready, no secrets
- [x] PASSED GitHub push to PeherSanghvi/GraphRag (public); UX fixes pushed after localhost video

## QA Audit — 19 Dec 2026
- [x] PASSED full audit→fix→test cycle; QA_AUDIT_CHECKLIST.md + reports/final-audit/
- [ ] BLOCKED final acceptance: semantic/similar ingestion, manual-10, A-D evaluation, GDS/BERTScore live, screenshots — exact local commands in reports/final-audit/remaining-limitations.md
