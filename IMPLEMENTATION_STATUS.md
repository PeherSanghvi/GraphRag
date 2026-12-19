# Implementation Status (18 Dec 2026)

## Environment verified here
Python 3.12.3, git 2.43, 4 CPUs, 7.8 GiB RAM (~250–370 MiB available), 149 GB disk,
**no Docker in this VM** (Docker IS installed on peher's own system — compose file
ready for her), no Neo4j, no LLM credentials yet, LLM provider choice pending.
PDF read in full (1 page, 5 phases) — primary spec with master prompt.

## Dataset schema findings (HF cards, checked 2026-12-18)
- `scientific_papers/pubmed` (PDF: alexaapo/scientific_papers): fields
  `article`, `abstract`, `section_names` ONLY. ~119,924 train rows, multi-GB.
  **No PubMed ID / title / pub_date** → PDF's "filter PubMedQA to IDs in the
  5,000 subset" cannot work by ID; title/pub_date will be null.
- PubMedQA `pqa_labeled` (PDF: pubmed_qa; HF: qiaojin/PubMedQA): `pubid`,
  `question`, `context{contexts,labels,meshes}`, `long_answer`, `final_decision`;
  1,000 expert-labelled rows.
- Implemented mitigation: hash article_ids, context-text matching with honest
  match report, no fabricated mapping. **Decision needed from peher** before
  Stage 6: (a) approve `ccdv/pubmed-summarization` (has `id`) as corpus,
  (b) corpus from PubMedQA contexts, or (c) accept text-match-only evaluation.

## What was built
Full backend (`src/graphrag/`: config, data, chunker, embeddings, entities,
graph, llm, rag_pipeline, evaluation, optimization, visualization), 5 scripts,
7-page Streamlit `app.py`, tests, docker-compose (Neo4j 5.26 + APOC + GDS),
pinned requirements, docs, evaluation notebook scaffold.

## Errors encountered & resolution
- Streamlit install in this VM timed out at 100 s (heavy pandas/pyarrow pull,
  ~250 MB RAM free) → UI launch BLOCKED here, compile-checked instead.
  Root cause: VM memory, not code. Retest on peher's machine.
- SciSpacy on Python 3.12: upstream nmslib matrix shows pip install fails;
  documented mamba/nmslib-metabrainz + Python 3.11 recommendation. Not attempted
  here (RAM). Model URL pinned to v0.5.4 (models lag package version).
- Heavy deps (torch etc.) deliberately not installed here; core designed with
  lazy imports so unit tests run for real without them.

## Blockers / what peher must provide
1. Run Docker Neo4j locally (commands in README) — or provide Aura instance.
2. LLM choice: Ollama local (free) or OpenAI key via secure entry/.env.
3. Dataset decision (a/b/c above) for evaluation matching.
4. GitHub repo URL (push permission given; connection handled by parent agent).
5. Ideally Python 3.11 venv for smoothest SciSpacy install.

## Commands (peher's machine)
See README "Setup" + "Run the pipeline". Order: install → .env →
docker compose up -d → check_environment → download_data → build_chunks →
ingest_graph → run_evaluation --manual-10 → run_evaluation → streamlit run app.py

## Update — 18 Dec 2026 night (peher's localhost, screen video)
- Streamlit UI **verified live** at localhost:8501 on peher's machine: all 7
  pages navigate, Research Library shows 6,000 real abstracts, Semantic
  Chunking page + t-SNE plot work, Configuration shows Neo4j connected
  (bolt://localhost:7687) with APOC+GDS plugins true.
- **Ingestion had not run there yet**: Chunks/Entities/Relationships = 0,
  Knowledge Graph empty, Research Assistant answered "insufficient evidence",
  evaluation not run, LLM provider unset (Ollama selected, OpenAI not
  configured). Root cause: missing pipeline step + unclear empty states.
- Fixes pushed after the video: first-run setup banner with exact next
  command on affected pages, plain-language page guide + "How to use",
  honest Ollama reachability/model probe, retrieval now searches all
  ingested strategies by default (fixed/sentence fast path works before
  semantic ingestion), Knowledge Graph shows a real sample subgraph after
  ingestion, driver connections closed properly. Tests: 30 passed, 2 skipped.
- Still pending on peher's machine: ingestion run + counts, LLM choice/run,
  manual-10, full evaluation, dataset-alternative decision.

## Update — 19 Dec 2026 (full QA audit)
- Live on peher's machine (OpenCode report): ingestion done for fixed+sentence
  — 6,000 articles, 28,285 chunks (13,631 + 14,654), 87,243 entities, 603,251
  relationships, green banner, Knowledge Graph canvas, cited answer in 52.63 s
  (Ollama llama3.2:3b-fast). Semantic ingestion, SEMANTIC_SIMILAR edges,
  evaluation still pending there.
- 6,000 vs PDF 5,000: no code default produces 6,000; explicit override or
  Neo4j MERGE accumulation. Validation/provenance added; rebuild to 5,000
  needs peher approval + backup (see reports/final-audit/).
- Audit fixes across data/chunker/entities/embeddings/graph/retrieval/LLM/
  evaluation/optimization/UI; tests 30/2 → **141 passed, 6 skipped**.
- Still BLOCKED (her machine only): semantic + similar ingestion, manual-10,
  A-D evaluation + real matched N, BERTScore/GDS live, screenshots/AppTest,
  dataset-alternative decision. Project NOT marked complete.
