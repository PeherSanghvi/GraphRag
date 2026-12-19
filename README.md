# GraphRAG — Research Intelligence

GraphRAG for Scientific Literature: semantic chunking + Neo4j knowledge graph +
graph-enhanced retrieval over PubMed abstracts, with rigorous evaluation.
Built from the project PDF (5 phases) and the master prompt (10 stages, 7-page UI).

> **Honest status (19 Dec 2026, after full QA audit):** UI verified live on
> peher's localhost:8501 with graph ingested — 6,000 articles, 28,285 chunks
> (13,631 fixed + 14,654 sentence; semantic not yet ingested), 87,243 entities,
> 603,251 relationships, green "Graph is ready" banner, cited Research
> Assistant answer (Ollama `llama3.2:3b-fast`). Root cause of 6,000 verified
> 19 Dec 2026: 5,000 corpus abstracts + 1,000 locally merged PubMedQA gold
> contexts; peher approved rebuilding to exactly 5,000 — safe repair/reset
> tooling is pushed (`scripts/repair_corpus.py`, dry-run default), live repair done 19 Dec 2026 (corpus now exactly 5,000, validation
> ok); rebuild then blocked at build_chunks by a semantic-chunker
> over-limit bug (<=2-sentence shortcut, max 345 tokens) — fixed
> code-side with regression tests, resume pending on her machine. Audit also fixed chunking, entity
> filtering, graph integrity/idempotency, retrieval scoring, honest
> resumable evaluation, and all 7 UI pages. Tests: **160 passed, 6 skipped**.
> Evaluation has NOT run yet — no metrics are claimed. See
> [QA_AUDIT_CHECKLIST.md](QA_AUDIT_CHECKLIST.md),
> [reports/final-audit/](reports/final-audit/remaining-limitations.md) and
> [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md).

## Architecture
```
PubMed abstracts ─► chunker.py (fixed / sentence / semantic)
                 ─► MiniLM embeddings (384-d) + SciSpacy entities
                 ─► Neo4j (:Article)-[:HAS_CHUNK]->(:Chunk)-[:MENTIONS]->(:Entity)
                          (:Chunk)-[:SEMANTIC_SIMILAR]->(:Chunk)   [cosine > 0.85]
Question ─► retrieve(): vector index ─► entity expansion (depth ≤ 2) ─► dedup/rerank
         ─► generate(): grounded LLM answer with [chunk_id] citations
Streamlit UI: Research Assistant · Knowledge Graph · Research Library ·
              Semantic Chunking · Model Evaluation · RAG Comparison · Configuration
```
See [ARCHITECTURE.md](ARCHITECTURE.md) for design decisions and learnings.

## Tech stack
Streamlit · Python 3.11/3.12 · Neo4j + APOC + GDS + Cypher + Neo4j Python Driver ·
Sentence Transformers `all-MiniLM-L6-v2` (384-d) · SciSpacy `en_core_sci_sm` ·
HDBSCAN/Agglomerative · scikit-learn · OpenAI API or Ollama/TGI ·
Hugging Face `scientific_papers/pubmed` + PubMedQA `pqa_labeled` · JSONL ·
Matplotlib/Plotly/PyVis/NetworkX · t-SNE/UMAP · rouge_score/bert_score · Docker · Git

## Setup on your machine (Docker installed)
```bash
git clone <your-repo-url> graphrag-scientific-literature
cd graphrag-scientific-literature
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt -r requirements-dev.txt
pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_core_sci_sm-0.5.4.tar.gz
cp .env.example .env        # set NEO4J_PASSWORD; set LLM_PROVIDER + key/model
docker compose up -d        # Neo4j 5.26 + APOC + GDS; UI http://localhost:7474, bolt :7687
python scripts/check_environment.py
```
> SciSpacy note: `scispacy==0.6.2` needs `spacy>=3.7,<3.9`, `numpy<2`, and its
> `nmslib` dependency is fragile on Python 3.12 (upstream suggests mamba
> `nmslib` or `nmslib-metabrainz`). Python 3.11 is the smoothest choice.

## How to use the app (plain language)
Left sidebar = pages. **Research Assistant** ask questions (needs ingestion +
LLM) · **Knowledge Graph** see papers/chunks/entities connected ·
**Research Library** browse downloaded abstracts · **Semantic Chunking**
compare chunking strategies · **Model Evaluation** quality scores ·
**RAG Comparison** Traditional vs GraphRAG answers · **Configuration**
connection/health checks. Every page explains itself at the top, and a setup
banner tells you exactly which step is pending and the command to run.
**Counts showing 0 / "insufficient evidence" = ingestion has not run yet**,
not a broken app: run the ingest command below, then refresh.

## Update + re-run (already cloned)
```bash
git pull
docker compose up -d
python scripts/check_environment.py
python scripts/download_data.py --validate-only   # corpus count/provenance check
python scripts/ingest_graph.py --validate-only    # graph integrity + counts
python scripts/ingest_graph.py --strategies semantic --skip-similar
python scripts/ingest_graph.py --strategies semantic --replace-similar
python scripts/run_evaluation.py --manual-10
python scripts/run_evaluation.py --limit 200 --no-generate
python scripts/run_evaluation.py --limit 200
streamlit run app.py            # http://localhost:8501, then refresh the page
```

## Run the pipeline
```bash
python scripts/download_data.py --corpus-size 5000     # streaming sample + PubMedQA
python scripts/build_chunks.py --limit 200             # validate small first
python scripts/build_chunks.py                         # all 3 strategies + t-SNE plot
python scripts/ingest_graph.py                         # schema, vector index, UNWIND ingest
python scripts/run_evaluation.py --manual-10           # PDF Phase 3 comparison table
python scripts/run_evaluation.py --limit 200           # PDF Phase 4 full evaluation (resumable)
streamlit run app.py                                   # http://localhost:8501
pytest -q                                              # unit tests; integration auto-skip
```

## LLM options
- **Ollama (local, free):** `ollama serve && ollama pull llama3.1` (peher's machine: `llama3.2:3b-fast`, set `OLLAMA_MODEL` to match `ollama list` exactly), keep
  `LLM_PROVIDER=ollama` in `.env`.
- **OpenAI:** set `LLM_PROVIDER=openai` and `OPENAI_API_KEY` in `.env` (never commit it).
- **TGI:** OpenAI-compatible endpoint — point the OpenAI client base URL at it.

##  Known dataset limitation 
`scientific_papers/pubmed` contains only `article`, `abstract`, `section_names` —
**no PubMed ID, title, or date**. So filtering PubMedQA to IDs in the 5,000-abstract
subset (PDF Phase 4) cannot work by ID. This repo: (1) uses deterministic hash
`article_id`s, (2) matches questions by context-text overlap and reports match
counts honestly, (3) never fabricates mappings. Alternatives needing your approval:
use `ccdv/pubmed-summarization` (has `id`), or build the corpus from PubMedQA
contexts themselves. See IMPLEMENTATION_STATUS.md.

## Evaluation
Recall@5/10 + MRR vs gold-article chunks; ROUGE-L + BERTScore vs `long_answer`;
4 configs (fixed/sentence/semantic vector + semantic graph). Results land in
`results/`; the UI shows **“Not evaluated”** until then. A high ROUGE score does
not guarantee good answers — read per-question outputs critically.

## Troubleshooting
- **Neo4j connection refused:** `docker compose ps`, check `.env` password matches.
- **Vector index missing:** rerun `scripts/ingest_graph.py` (idempotent).
- **SciSpacy install fails:** see note above; try Python 3.11 / mamba.
- **LLM unavailable in UI:** check Configuration page status; start Ollama or set key.
- **Empty pages / counts 0 / "insufficient evidence":** ingestion has not run
  yet. Run `python scripts/ingest_graph.py --strategies fixed sentence
  --skip-similar`, then refresh. The setup banner on each page says the same.
- **LLM status warning:** Configuration page probes Ollama for real — start
  `ollama serve` + `ollama pull llama3.1`, or set OpenAI key in local `.env`.

## Repo hygiene
`.env`, datasets, models and caches are git-ignored. Never commit secrets.
