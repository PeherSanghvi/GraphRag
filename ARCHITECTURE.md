# Architecture & Design Decisions

## Data flow
HF datasets → `data.py` (clean/dedup/sample/stats) → `chunker.py` (3 strategies,
JSONL) → embeddings (MiniLM 384-d) + entities (SciSpacy) → `graph.py` (Neo4j
constraints, `chunk_embedding` vector index 384/cosine, UNWIND idempotent ingest,
SEMANTIC_SIMILAR > 0.85) → `rag_pipeline.py` retrieve/generate →
`optimization.py` (decomposition, GDS rerank) → Streamlit `app.py` (7 pages).
`evaluation.py` benchmarks 4 configs resumably.

## Key decisions
- **Lazy imports everywhere** for heavy deps (torch, spacy, neo4j, streamlit):
  core logic unit-tests on a 250 MB-RAM VM; failures surface as clear guidance.
- **Pure-python fallbacks** only where semantics are identical: agglomerative
  clustering (when HDBSCAN/sklearn absent), ROUGE-L LCS (when rouge_score absent).
  BERTScore has no fallback → reported "Not evaluated", never faked.
- **Strategy-tagged chunks** (`Chunk.strategy`, chunk_id `article::strategy::i`)
  so 3 chunkings coexist in one graph for fair comparison. Note: chunk counts
  differ per strategy, which affects Recall@k denominators — documented in eval.
- **Rerank:** combined = vector score + min(0.05·shared_entities, 0.20)/distance.
  Graph-only chunks can surface but cannot outrank strong vector hits on bonus alone.
- **Grounded generation:** system prompt restricts to evidence, requires
  [chunk_id] citations, treats passages as untrusted data (prompt-injection guard),
  and returns explicit insufficient-evidence when retrieval is empty.
- **Idempotent ingestion:** MERGE on article_id/chunk_id/entity name; safe reruns.
- **Resumable evaluation:** per-question JSONL append; completed (config, pubid)
  pairs skipped so LLM calls are never repeated.

## Why semantic chunking matters (PDF learning note)
Fixed 100-token cuts split mid-argument; sentence-boundary keeps grammar but mixes
topics. Semantic clustering groups sentences by meaning, so a chunk is one coherent
idea — retrieval returns focused evidence and entity links connect related ideas
across papers. Verify with the t-SNE/UMAP plot (`results/semantic_clusters_*.png`)
and by inspecting clusters on the Semantic Chunking page: cohesive clusters should
share entities/methods, not just boilerplate words.

## Critically evaluating ROUGE (PDF learning note)
ROUGE-L measures word overlap with the PubMedQA long answer (the abstract's
conclusion). It rewards copying phrasing, penalises correct paraphrase, and says
nothing about factual grounding. Always pair it with BERTScore, citation checks,
and reading actual answers (RAG Comparison page / manual-10 table).

## Security
Parameterized Cypher only; secrets only via `.env` (git-ignored, never displayed
in UI); input validation on questions/top-k; retrieved text treated as untrusted.

## Audit decisions (19 Dec 2026)
- **Validation over assumption:** corpus manifest + `validate_corpus()`,
  graph `validate_graph()` integrity report, honest match report with real N.
- **Scores are genuine:** vector score = recomputed cosine; graph-expanded
  chunks carry real cosine + shared-entity bonus (previously 0, dead code);
  weak evidence (<0.10) refuses instead of hallucinating; citations validated.
- **Not evaluated ≠ zero:** missing strategy/evaluation yields None metrics
  end-to-end, UI renders gaps, never 0.
- **Bounded similarity:** SEMANTIC_SIMILAR same-strategy, canonical direction,
  NumPy-blocked with size guard + prune; numpy import subprocess-probed.
- **Entity identity:** lowercase canonical name is the MERGE key; display_name
  preserves case; filtering is pure/testable without SciSpacy.
