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

## Update — 19 Dec 2026 (corpus repair decision)
- Root cause verified from her `--validate-only` output: articles.jsonl =
  5,000 `scientific_papers/pubmed` + 1,000 locally merged `pubmedqa/context`
  gold articles (code never merges them; keeping them would bias evaluation).
  Peher approved: rebuild to exactly 5,000 corpus abstracts. Backups exist on
  her machine (`data\processed_backup_2026-12-19`,
  `data\chunks_backup_2026-12-19`); graph still 6,000 articles, semantic 0.
- Implemented + tested: `scripts/repair_corpus.py` (dry-run default,
  timestamped backup before apply, non-corpus records preserved in
  removed_non_corpus_records.jsonl, idempotent, refuses wrong kept count),
  validation errors naming non-corpus sources + repair command, guarded
  graph reset (`ingest_graph.py --reset-graph --confirm-reset-graph`, graph
  data only, never .env/credentials), ingestion corpus-validation +
  stale-chunk refusal. Tests: **167 passed, 6 skipped**.
- Live repair DONE on her machine 19 Dec 2026 (kept 5,000, removed 1,000
  pubmedqa/context preserved, validation ok); chunk rebuild then FAILED
  at semantic step (over-limit 345-token chunk from <=2-sentence shortcut,
  4,077 articles affected) — chunker fixed + regression tests; sidebar
  nav contrast/active-color CSS fixed; corpus/graph mismatch banner added.
- Still BLOCKED (her machine only): chunk rebuild resume + graph
  reset + re-ingestion (all strategies) + SEMANTIC_SIMILAR, manual-10, A-D
  evaluation + real matched N, BERTScore/GDS live, screenshots/AppTest.
  Project NOT marked complete; no evaluation metrics exist yet.

## 19 Dec 2026 evening — simplification + speed + evaluation overhaul
- Live graph verified: 5,000 articles / 33,737 chunks / 75,250 entities /
  710,927 relationships / 362 SEMANTIC_SIMILAR, validation OK. Manual-10
  stopped honestly at matched N=0 (no PMID, zero overlap) — that is the
  cause of empty Model Evaluation scores.
- UI: 7 pages -> 4 PDF-required pages (Research Assistant, Knowledge Graph,
  Semantic Chunking, Model Evaluation); Research Library / RAG Comparison /
  Configuration removed from nav (backend kept; status in sidebar footer).
  Sidebar nav = styled st.radio, uniform rows (button CSS failed twice).
  Relationship labels permanently OFF, no toggle. KG default 40 nodes,
  legend explained in plain words.
- Speed: cached pipeline/embedder/driver, top_k 5->4, prompt chunks capped
  900 chars, short [1] citations, Ollama num_predict=350/temperature 0.1/
  keep_alive, streaming answers, cached chunk counts, smaller expansion.
- Evidence: refuse only when retrieval finds ~nothing (threshold 0.02);
  modest evidence answers with weak_evidence flag. Citation format [1]
  (hash chunk_ids made the 3B model miscite -> false 'insufficient').
- Evaluation: new PubMedQA-context mode (`eval_context.py`, default in
  run_evaluation.py): 1,000 contexts indexed, A-D configs, retrieval N and
  generation N separate, resumable, real scores. Live run + screenshots
  NOT_VERIFIED until peher runs it. Tests: 167 passed, 6 skipped.
