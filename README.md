# GraphRAG — Research Intelligence

GraphRAG for Scientific Literature: semantic chunking + Neo4j knowledge graph +
graph-enhanced retrieval over PubMed abstracts, with rigorous evaluation.
Built from the project PDF (5 phases) and the master prompt (10 stages, 7-page UI).

> **Honest status:** code-complete and unit-tested (20 passed, 2 integration tests
> skipped). Live Neo4j / LLM / dataset / evaluation runs require your machine
> (Docker + credentials) — see [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md).
> No metrics are claimed until evaluation actually runs.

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
- **Ollama (local, free):** `ollama serve && ollama pull llama3.1`, keep
  `LLM_PROVIDER=ollama` in `.env`.
- **OpenAI:** set `LLM_PROVIDER=openai` and `OPENAI_API_KEY` in `.env` (never commit it).
- **TGI:** OpenAI-compatible endpoint — point the OpenAI client base URL at it.

## ⚠️ Known dataset limitation (important)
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
- **Empty pages:** run download → chunks → ingest in order; pages show guidance.

## Repo hygiene
`.env`, datasets, models and caches are git-ignored. Never commit secrets.
