# GraphRAG — Research Intelligence

GraphRAG for Scientific Literature: semantic chunking + Neo4j knowledge graph +
graph-enhanced retrieval over PubMed abstracts, with rigorous evaluation.
Built from the project PDF (5 phases); UI simplified 19 Dec 2026 to the 4 PDF-required pages.

> **Honest status (19 Dec 2026 evening):** graph rebuilt and verified live
> on peher's machine — exactly **5,000 articles, 33,737 chunks** (fixed
> 11,121 + sentence 11,270 + semantic 11,346), **75,250 entities, 710,927
> relationships** (362 SEMANTIC_SIMILAR), validation OK, cited answers via
> local Ollama `llama3.2:3b-fast`. UI simplified to the **4 PDF-required
> pages** with uniform radio navigation, streaming answers, permanently
> label-free graph edges. Evaluation: matching PubMedQA to the 5,000 corpus
> is honestly **N=0** (no PMID, zero text overlap — verified live), so
> evaluation now runs on the **PubMedQA-context corpus** (see Evaluation);
> live scores pending her run, none claimed yet. Tests: **167 passed,
> 6 skipped**. See [QA_AUDIT_CHECKLIST.md](QA_AUDIT_CHECKLIST.md) and
> [IMPLEMENTATION_STATUS.md](IMPLEMENTATION_STATUS.md).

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
Left sidebar = 4 pages (uniform rows) + Neo4j/LLM status footer.
**Research Assistant** ask questions, answers stream in with [1] citations ·
**Knowledge Graph** clean sample/entity neighbourhood (dark box = paper,
teal dot = chunk, mint diamond = entity; no labels on lines) ·
**Semantic Chunking** compare the 3 strategies + t-SNE plot ·
**Model Evaluation** quality scores. Research Library / RAG Comparison /
Configuration pages were removed 19 Dec 2026 (not PDF-required; backend
kept, Traditional-vs-GraphRAG is the Assistant mode toggle + evaluation
configs C vs D).

## Update + re-run (already cloned)
```bash
git pull
docker compose up -d
python scripts/check_environment.py
python scripts/download_data.py --validate-only   # corpus count/provenance check
python scripts/ingest_graph.py --validate-only    # graph integrity + counts
python scripts/ingest_graph.py --strategies semantic --skip-similar
python scripts/ingest_graph.py --strategies semantic --replace-similar
python scripts/run_evaluation.py --limit 200 --generate-limit 25
python scripts/run_evaluation.py --manual-10
streamlit run app.py            # http://localhost:8501 (restart after pull)
```

## Run the pipeline
```bash
python scripts/download_data.py --corpus-size 5000     # streaming sample + PubMedQA
python scripts/build_chunks.py --limit 200             # validate small first
python scripts/build_chunks.py                         # all 3 strategies + t-SNE plot
python scripts/ingest_graph.py                         # schema, vector index, UNWIND ingest
python scripts/run_evaluation.py --manual-10           # PDF Phase 3 comparison table
python scripts/run_evaluation.py --limit 200 --generate-limit 25  # PDF Phase 4 (resumable)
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
subset (PDF Phase 4) cannot work by ID — verified live: text matching also
gives **N=0** (zero overlap). So evaluation uses the PubMedQA contexts
themselves as the evaluation corpus (below), clearly labelled, while the
5,000-abstract graph remains the demo corpus. `--mode corpus` keeps the old
honest text-match. Mappings/scores are never fabricated.

## Evaluation
Default mode = **PubMedQA-context evaluation**: all 1,000 `pqa_labeled`
contexts indexed (fixed/sentence/semantic chunks, MiniLM), each question's
gold article is its own context. Recall@5/10 + MRR on `--limit` questions
(fast, no LLM); ROUGE-L + BERTScore vs `long_answer` on `--generate-limit`
(local LLM is slow). 4 configs: A fixed+vector, B sentence+vector,
C semantic+vector (Traditional), D semantic+entity-graph expansion
(GraphRAG). Resumable checkpoints; real Ns reported, never padded.
Results land in `results/` and the Model Evaluation page. A high ROUGE
score does not guarantee good answers — read per-question outputs.

## Troubleshooting
- **Neo4j connection refused:** `docker compose ps`, check `.env` password matches.
- **Vector index missing:** rerun `scripts/ingest_graph.py` (idempotent).
- **SciSpacy install fails:** see note above; try Python 3.11 / mamba.
- **LLM unavailable in UI:** sidebar footer shows LLM status; start Ollama or set key in `.env`.
- **Empty pages / counts 0 / "insufficient evidence":** ingestion has not run
  yet. Run `python scripts/ingest_graph.py --strategies fixed sentence
  --skip-similar`, then refresh. The setup banner on each page says the same.
- **Slow answers:** local 3B model; answers stream, output capped at 350
  tokens, top-k default 4. Expect ~10–40 s per answer.

## Project structure
```
app.py                  Streamlit UI (4 pages)
src/graphrag/           backend: chunker, embeddings, entities, graph,
                        rag_pipeline, evaluation, eval_context, optimization
scripts/                download_data, build_chunks, ingest_graph,
                        run_evaluation, repair_corpus, check_environment
tests/                  pytest suite (167 passed, 6 skipped)
notebooks/              evaluation.ipynb (reads real results/)
data/ results/          generated locally, git-ignored (.gitkeep only)
docker-compose.yml      Neo4j + APOC + GDS
requirements.txt        pinned dependencies (+ requirements-dev.txt)
README.md ARCHITECTURE.md IMPLEMENTATION_STATUS.md
TEST_REPORT.md QA_AUDIT_CHECKLIST.md
```
Cleaned 19 Dec 2026: removed redundant audit report folder, stale
checklist and placeholder folders; caches/junk are git-ignored.

## Repo hygiene
`.env`, datasets, models and caches are git-ignored. Never commit secrets.

## PDF alignment (re-checked 19 Dec 2026)
| PDF phase | Where it lives |
|---|---|
| 1 Semantic chunking (3 strategies, JSONL, t-SNE/UMAP) | `chunker.py`, `build_chunks.py`, Semantic Chunking page |
| 2 Neo4j graph (Article/Chunk/Entity, HAS_CHUNK/MENTIONS/SEMANTIC_SIMILAR >0.85, 384-d vector index, UNWIND) | `graph.py`, `ingest_graph.py`, Knowledge Graph page |
| 3 Retrieval+generation (`retrieve(query, top_k, expand_graph)`, depth ≤2, dedup/rerank, manual 10 vs/without graph) | `rag_pipeline.py`, Research Assistant, `--manual-10` |
| 4 Evaluation (~200 questions, Recall@5/10, MRR, ROUGE-L, BERTScore, fixed baseline) | `evaluation.py` + `eval_context.py`, Model Evaluation page, `notebooks/evaluation.ipynb` |
| 5 Optimisation + demo (query decomposition, GDS PageRank/Betweenness rerank, Streamlit + PyVis, README) | `optimization.py`, 4-page Streamlit app |

Deviation (documented, unavoidable): PDF Phase 4 filters PubMedQA by
pubmed_id in the 5,000 subset, but `scientific_papers/pubmed` has no IDs and
zero text overlap (N=0 verified), so evaluation runs on the PubMedQA-context
corpus instead. Everything else follows the PDF stack exactly.


