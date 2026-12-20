# GraphRAG — Research Intelligence

**GraphRAG for Scientific Literature:** semantic chunking + a Neo4j knowledge
graph + graph-enhanced retrieval, answering questions over PubMed abstracts
with grounded, cited answers and rigorous evaluation.

Built phase-by-phase from the project PDF (5 phases). The Streamlit UI has
exactly the 4 pages the project needs: **Research Assistant · Knowledge
Graph · Semantic Chunking · Model Evaluation**.

## Verified live snapshot

Run and verified on a local machine (20 Dec 2026) — real numbers, nothing
estimated:

| Item | Value |
|---|---|
| Corpus | 5,000 PubMed abstracts (`scientific_papers/pubmed`) |
| Chunks | 33,737 — fixed 11,121 · sentence 11,270 · semantic 11,346 |
| Entities (SciSpacy) | 75,250 |
| Relationships | 710,927 (incl. 362 `SEMANTIC_SIMILAR`, cosine > 0.85) |
| Embeddings | `all-MiniLM-L6-v2`, 384-d, Neo4j vector index (cosine) |
| LLM | Local Ollama `llama3.2:3b-fast` (OpenAI / TGI also supported) |
| Tests | **173 passed, 6 skipped** (skipped = live Neo4j/LLM/UI in CI-less VM) |
| Evaluation | Config C `semantic_vector` (20 Dec 2026): Recall@5 **0.6178** · Recall@10 **0.6642** · MRR **0.9777** (retrieval N=200) · ROUGE-L **0.1489** · BERTScore F1 **0.8489** (generation N=25); other configs partial/resumable (see Evaluation) |

## What it does

1. **Semantic chunking (PDF Phase 1)** — three strategies over the same
   abstracts: fixed-token (100 tokens, no overlap), sentence-boundary, and
   semantic clustering (sentence embeddings → HDBSCAN/Agglomerative).
   Chunks saved as JSONL (`article_id`, `chunk_id`, `text`, `strategy`);
   t-SNE/UMAP plot checks topical cohesion.
2. **Knowledge graph (Phase 2)** — Neo4j (APOC + GDS) schema
   `(:Article)-[:HAS_CHUNK]->(:Chunk)-[:MENTIONS]->(:Entity)` plus
   `(:Chunk)-[:SEMANTIC_SIMILAR]->(:Chunk)`; 384-d vector index on
   `Chunk.embedding`; idempotent `UNWIND` batch ingest via the Python driver.
3. **Graph-enhanced retrieval + generation (Phase 3)** —
   `retrieve(query, top_k, expand_graph=True)`: vector search, then entity
   expansion `Chunk→Entity←Chunk` (depth ≤ 2), deduplication and reranking;
   the LLM answers only from retrieved context, streaming, with `[1]`
   citations. A Traditional-vs-GraphRAG toggle and a manual 10-question
   with/without-graph comparison are included.
4. **Evaluation (Phase 4)** — Recall@5, Recall@10, MRR, ROUGE-L and
   BERTScore F1 across 4 configurations (see Evaluation below).
5. **Optimisation + demo (Phase 5)** — query decomposition for multi-hop
   questions, Neo4j GDS PageRank/Betweenness reranking, and the 4-page
   Streamlit + PyVis interactive demo.

## Architecture

```
PubMed abstracts ─► chunker.py (fixed / sentence / semantic)
                 ─► MiniLM embeddings (384-d) + SciSpacy entities
                 ─► Neo4j (:Article)-[:HAS_CHUNK]->(:Chunk)-[:MENTIONS]->(:Entity)
                          (:Chunk)-[:SEMANTIC_SIMILAR]->(:Chunk)   [cosine > 0.85]
Question ─► retrieve(): vector index ─► entity expansion (depth ≤ 2) ─► dedup/rerank
         ─► generate(): grounded streaming LLM answer with [1] citations
Streamlit UI (4 pages): Research Assistant · Knowledge Graph ·
                        Semantic Chunking · Model Evaluation
```

Design decisions, trade-offs and learnings: [ARCHITECTURE.md](ARCHITECTURE.md).
Current status and honest open items: [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md).

## Tech stack

Streamlit · Python 3.11 (smoothest) / 3.12 · Neo4j 5.26 + APOC + GDS + Cypher +
Neo4j Python Driver · Sentence Transformers `all-MiniLM-L6-v2` (384-d) ·
SciSpacy `en_core_sci_sm` · HDBSCAN/Agglomerative · scikit-learn ·
Ollama / OpenAI API / TGI · Hugging Face `scientific_papers/pubmed` +
PubMedQA `pqa_labeled` · JSONL · Matplotlib/Plotly/PyVis/NetworkX ·
t-SNE/UMAP · `rouge_score`/`bert_score` · Docker · Git

## Setup (Docker installed)

First-time installs: Python 3.11, the pinned pip requirements, the SciSpacy
model, the Neo4j Docker image, the datasets, and (for local LLM) Ollama +
a model. Then:

```bash
git clone https://github.com/PeherSanghvi/GraphRag.git
cd GraphRag
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt -r requirements-dev.txt
pip install https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/v0.5.4/en_core_sci_sm-0.5.4.tar.gz
cp .env.example .env             # Windows: copy .env.example .env
# edit .env: set NEO4J_PASSWORD and LLM_PROVIDER (+ key/model) — never commit .env
docker compose up -d             # Neo4j + APOC + GDS; browser http://localhost:7474, bolt :7687
python scripts/check_environment.py
```

> SciSpacy note: `scispacy==0.6.2` needs `spacy>=3.7,<3.9`, `numpy<2`, and its
> `nmslib` dependency is fragile on Python 3.12. Python 3.11 is the
> smoothest choice.

## Run the pipeline

```bash
python scripts/download_data.py --corpus-size 5000     # streaming sample + PubMedQA
python scripts/build_chunks.py --limit 200             # validate small first
python scripts/build_chunks.py                         # all 3 strategies + t-SNE plot
python scripts/ingest_graph.py                         # schema, vector index, UNWIND ingest
python scripts/run_evaluation.py --manual-10           # PDF Phase 3 comparison table
python scripts/run_evaluation.py --limit 200 --generate-limit 25  # PDF Phase 4 (resumable)
streamlit run app.py                                   # http://localhost:8501
pytest -q                                              # 173 passed, 6 skipped
```

Already cloned and just updating? `git pull`, kill the old Streamlit on
port 8501, then start it fresh — a browser refresh alone keeps running the
old code.

## Using the app

- **Research Assistant** — ask a question (e.g. *"Does metformin improve
  outcomes in type 2 diabetes?"*); the answer streams in with `[1]`
  citations and source references. Toggle Traditional RAG vs GraphRAG to
  see what graph expansion adds. Local 3B answers take roughly 50–85 s.
- **Knowledge Graph** — clean PyVis sample / entity neighbourhood
  (dark box = paper, teal dot = chunk, mint diamond = entity; edge labels
  intentionally off so the graph stays readable).
- **Semantic Chunking** — compare the 3 strategies side by side + t-SNE plot.
- **Model Evaluation** — Recall@5/10, MRR, ROUGE-L, BERTScore F1 per
  configuration, with downloadable per-question results. Partial scores
  from an in-progress/resumed run are shown as partial — never padded.

## Evaluation

**Known dataset limitation (documented, unavoidable):**
`scientific_papers/pubmed` contains only `article`, `abstract`,
`section_names` — **no PubMed ID, title, or date**. Filtering PubMedQA to
IDs in the 5,000-abstract subset (PDF Phase 4) therefore cannot work by ID,
and text matching was verified live to give **N=0** (zero overlap).

So evaluation runs in **PubMedQA-context mode**: all 1,000 `pqa_labeled`
contexts are indexed (fixed/sentence/semantic chunks, MiniLM) and each
question's gold article is its own context, clearly labelled and kept
separate from the 5,000-abstract demo corpus. `--mode corpus` keeps the old
honest text-match. Mappings and scores are never fabricated.

- **Metrics:** Recall@5 + Recall@10 + MRR (retrieval, `--limit` questions,
  fast, no LLM); ROUGE-L + BERTScore F1 vs the `long_answer`
  (`--generate-limit` questions; the local LLM is slow, so generation is
  checkpointed and resumable — interrupting and rerunning never redoes
  finished work).
- **4 configurations:** A fixed+vector · B sentence+vector ·
  C semantic+vector (Traditional RAG) · D semantic+entity-graph expansion
  (GraphRAG) — so the fixed-chunk baseline and the graph's contribution are
  both measured, as the PDF asks.
- **Status:** retrieval complete at N=200 per configuration; answer
  generation in progress (resumable), with partial metrics already visible
  on the Model Evaluation page. Exact final scores are reported from
  `results/evaluation_aggregate.json` once the run completes — a high
  ROUGE score alone does not guarantee good answers, so per-question
  outputs (`results/evaluation_per_question.jsonl`) are kept for reading.

### Results so far (verified live, 20 Dec 2026)

Config **C — `semantic_vector`** (semantic chunks, vector-only / Traditional
RAG), as displayed on the Model Evaluation page:

| Metric | Score | N |
|---|---:|---:|
| Recall@5 | 0.6178 | retrieval N = 200 |
| Recall@10 | 0.6642 | retrieval N = 200 |
| MRR | 0.9777 | retrieval N = 200 |
| ROUGE-L | 0.1489 | generation N = 25 |
| BERTScore F1 | 0.8489 | generation N = 25 |

These are the exact displayed values for this one configuration. The other
configurations (A, B, D) are still partial/resumable, so their scores are
not claimed here yet — they will be added from
`results/evaluation_aggregate.json` as each completes, never estimated.

## LLM options

- **Ollama (local, free):** `ollama serve && ollama pull llama3.1`, keep
  `LLM_PROVIDER=ollama` in `.env`, and set `OLLAMA_MODEL` to match
  `ollama list` exactly (the verified local run uses `llama3.2:3b-fast`).
- **OpenAI:** `LLM_PROVIDER=openai` + `OPENAI_API_KEY` in `.env` (never commit it).
- **TGI:** OpenAI-compatible endpoint — point the OpenAI client base URL at it.

## Troubleshooting

- **Neo4j connection refused / auth error:** `docker compose ps`; the
  password in your local `.env` must match the one Neo4j was first started
  with.
- **Vector index missing:** rerun `python scripts/ingest_graph.py` (idempotent).
- **SciSpacy install fails:** see the setup note; use Python 3.11.
- **LLM unavailable in UI:** start Ollama or set the API key in `.env`;
  the sidebar shows live Neo4j/LLM status.
- **Empty pages / counts 0 / "insufficient evidence":** ingestion has not
  run yet — `python scripts/ingest_graph.py --strategies fixed sentence
  --skip-similar`, then restart the app.
- **Evaluation page shows no scores:** scores appear from the run's
  checkpoints as soon as retrieval/generation rows exist; if it says
  "Not evaluated yet", run
  `python scripts/run_evaluation.py --limit 200 --generate-limit 25`
  (resumable) and restart Streamlit.

## Project structure

```
app.py                  Streamlit UI (4 pages)
src/graphrag/           backend: chunker, embeddings, entities, graph,
                        rag_pipeline, evaluation, eval_context,
                        optimization, status, visualization
scripts/                download_data, build_chunks, ingest_graph,
                        run_evaluation, repair_corpus, check_environment
tests/                  pytest suite (173 passed, 6 skipped)
notebooks/              evaluation.ipynb (reads real results/)
data/ results/          generated locally, git-ignored
docker-compose.yml      Neo4j 5.26 + APOC + GDS
requirements.txt        pinned dependencies (+ requirements-dev.txt)
.env.example            placeholder settings only — copy to .env, never commit .env
README.md ARCHITECTURE.md IMPLEMENTATION_STATUS.md
TEST_REPORT.md QA_AUDIT_CHECKLIST.md
```

## PDF alignment

| PDF phase | Where it lives |
|---|---|
| 1 Semantic chunking (3 strategies, JSONL, t-SNE/UMAP) | `chunker.py`, `build_chunks.py`, Semantic Chunking page |
| 2 Neo4j graph (Article/Chunk/Entity, HAS_CHUNK/MENTIONS/SEMANTIC_SIMILAR > 0.85, 384-d vector index, UNWIND) | `graph.py`, `ingest_graph.py`, Knowledge Graph page |
| 3 Retrieval + generation (`retrieve(query, top_k, expand_graph)`, depth ≤ 2, dedup/rerank, manual 10 with vs without graph) | `rag_pipeline.py`, Research Assistant, `--manual-10` |
| 4 Evaluation (~200 questions, Recall@5/10, MRR, ROUGE-L, BERTScore, fixed baseline) | `evaluation.py` + `eval_context.py`, Model Evaluation page, `notebooks/evaluation.ipynb` |
| 5 Optimisation + demo (query decomposition, GDS PageRank/Betweenness rerank, Streamlit + PyVis, README) | `optimization.py`, 4-page Streamlit app, this README |

The one deviation is the Phase 4 dataset matching described under
Evaluation — forced by the corpus having no PubMed IDs, verified N=0, and
handled honestly instead of fabricating a mapping. Everything else follows
the PDF stack exactly; no extra frameworks were introduced.

## Repo hygiene

`.env`, datasets, models and caches are git-ignored. Secrets live only in
your local `.env` — never commit them.


