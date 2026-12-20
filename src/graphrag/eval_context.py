"""PubMedQA-context evaluation mode (the mode that actually produces scores).

Why this exists: scientific_papers/pubmed has no PubMed ID and its abstracts
have zero text overlap with PubMedQA contexts (verified live 2026-12-19:
matched N=0 of 1,000), so questions cannot be matched to the 5,000-article
demo corpus and Model Evaluation stayed empty forever.

Here the evaluation corpus is built from the 1,000 pqa_labeled contexts
themselves: each question's gold article is its own context (article_id
'pubmedqa::<pubid>'), all 1,000 contexts are indexed as distractors, and
configs A-D (fixed/sentence/semantic vector, semantic + entity-graph
expansion) are scored with real Recall@5/10, MRR, ROUGE-L and BERTScore.
This is a SEPARATE evaluation corpus from the 5,000-article demo graph and
is labelled as such in every output. Nothing is padded or fabricated: the
real N (retrieval and generation separately) is reported.

Graph expansion (config D) is in-memory entity co-mention expansion over the
semantic chunks (SciSpacy entities when available, else the dataset's own
MeSH terms found in the chunk text) — no Neo4j needed for evaluation.
"""
from __future__ import annotations

import time
from pathlib import Path

from .chunker import STRATEGIES, chunk_article
from .config import SETTINGS, Settings
from .embeddings import cosine_similarity
from .evaluation import CONFIGS, evaluate, write_evaluation_outputs
from .llm import LLMClient
from .rag_pipeline import RAGPipeline, RetrievedChunk, deduplicate_and_rerank

EVAL_CORPUS_NOTE = (
    "Evaluation corpus = PubMedQA pqa_labeled contexts (each question's gold "
    "article is its own context; all contexts indexed as distractors). This "
    "is separate from the 5,000-article scientific_papers demo corpus "
    "because that dataset has no PubMed ID and zero text overlap with "
    "PubMedQA, so ID/text matching there yields N=0. Scores are real, "
    "computed on the reported N, never padded.")


def build_context_corpus(qa: list[dict]) -> tuple[list[dict], list[dict], dict]:
    """(questions with gold_article_id, articles, report) from PubMedQA rows.
    Rows without a question/context or with a duplicate pubid are skipped and
    counted, never invented."""
    questions, articles, seen = [], [], set()
    skipped = duplicates = 0
    for row in qa:
        pubid = str(row.get("pubid") or "").strip()
        question = (row.get("question") or "").strip()
        context = (row.get("context") or "").strip()
        if not pubid or not question or not context:
            skipped += 1
            continue
        if pubid in seen:
            duplicates += 1
            continue
        seen.add(pubid)
        article_id = f"pubmedqa::{pubid}"
        articles.append({"article_id": article_id, "abstract": context,
                         "title": None, "pub_date": None,
                         "meshes": row.get("meshes") or [],
                         "source": "qiaojin/PubMedQA/pqa_labeled context"})
        questions.append({**row, "pubid": pubid, "question": question,
                          "gold_article_id": article_id,
                          "match_method": "pubmedqa_context",
                          "match_score": 1.0})
    report = {"qa_total": len(qa), "matched": len(questions),
              "skipped_missing_fields": skipped,
              "duplicates_skipped": duplicates,
              "method": "gold article = the question's own PubMedQA context",
              "note": EVAL_CORPUS_NOTE}
    return questions, articles, report


class _NoGraph:
    """Placeholder so RAGPipeline.generate (LLM-only) can be reused."""


class ContextIndexPipeline:
    """In-memory retrieve/generate/answer over PubMedQA-context chunks.
    Same interface evaluate()/manual_comparison() expect from RAGPipeline."""

    def __init__(self, articles: list[dict], embedder, llm=None,
                 settings: Settings = SETTINGS, entity_extractor=None):
        self.settings = settings
        self.embedder = embedder
        self.llm = llm or LLMClient(settings)
        self._gen = RAGPipeline(settings, embedder=embedder,
                                graph=_NoGraph(), llm=self.llm)
        self.chunks: dict[str, list[dict]] = {}
        self.embeddings: dict[str, list[list[float]]] = {}
        for strategy in STRATEGIES:
            chunks = []
            for article in articles:
                chunks.extend(c.to_dict() for c in chunk_article(
                    article, strategy,
                    embedder=embedder if strategy == "semantic" else None))
            self.chunks[strategy] = chunks
            self.embeddings[strategy] = (
                embedder.encode([c["text"] for c in chunks]) if chunks else [])
        self.entity_source = self._build_entities(articles, entity_extractor)

    def _build_entities(self, articles, entity_extractor) -> str:
        """Entity mentions per semantic chunk for config-D expansion."""
        semantic = self.chunks["semantic"]
        self.chunk_entities: dict[str, set[str]] = {}
        if entity_extractor is not None:
            try:
                batches = entity_extractor.extract_batch(
                    [c["text"] for c in semantic])
                for chunk, entities in zip(semantic, batches):
                    self.chunk_entities[chunk["chunk_id"]] = {
                        e.name for e in entities}
                return "scispacy"
            except Exception:
                pass  # fall through to MeSH terms, labelled honestly
        meshes = {a["article_id"]: [str(m).lower() for m in a.get("meshes") or []]
                  for a in articles}
        all_meshes = sorted({m for terms in meshes.values() for m in terms
                             if len(m) > 2})
        for chunk in semantic:
            text = chunk["text"].lower()
            self.chunk_entities[chunk["chunk_id"]] = {
                m for m in all_meshes if m in text}
        return "pubmedqa_mesh_terms"

    def gold_chunks_by_article(self) -> dict[str, dict[str, set[str]]]:
        gold: dict[str, dict[str, set[str]]] = {}
        for strategy, chunks in self.chunks.items():
            for chunk in chunks:
                gold.setdefault(chunk["article_id"], {}).setdefault(
                    strategy, set()).add(chunk["chunk_id"])
        return gold

    def retrieve(self, query: str, top_k: int = 10, expand_graph: bool = False,
                 strategy: str | None = "semantic") -> list[RetrievedChunk]:
        strategy = strategy or "semantic"
        if strategy not in STRATEGIES:
            raise ValueError(f"unknown strategy {strategy!r}")
        chunks = self.chunks[strategy]
        if not chunks:
            return []
        q_emb = self.embedder.encode([query])[0]
        scored = sorted(
            ((cosine_similarity(q_emb, emb), i)
             for i, emb in enumerate(self.embeddings[strategy])),
            reverse=True)
        seed_n = max(top_k, 10) if expand_graph else top_k
        seeds = scored[:seed_n]
        out = [RetrievedChunk(chunks[i]["chunk_id"], chunks[i]["article_id"],
                              chunks[i]["text"], strategy, round(score, 6), 0,
                              source="vector")
               for score, i in seeds]
        if expand_graph and strategy == "semantic":
            seed_entities: set[str] = set()
            for _, i in seeds:
                seed_entities |= self.chunk_entities.get(
                    chunks[i]["chunk_id"], set())
            seed_ids = {chunks[i]["chunk_id"] for _, i in seeds}
            neighbours = []
            for score, i in scored:
                chunk = chunks[i]
                if chunk["chunk_id"] in seed_ids:
                    continue
                shared = self.chunk_entities.get(
                    chunk["chunk_id"], set()) & seed_entities
                if shared:
                    neighbours.append((len(shared), score, i, sorted(shared)))
            neighbours.sort(reverse=True)
            out += [RetrievedChunk(
                        chunks[i]["chunk_id"], chunks[i]["article_id"],
                        chunks[i]["text"], strategy, round(score, 6), 2,
                        shared, source="graph_expansion",
                        shared_entity_names=names[:5])
                    for shared, score, i, names in neighbours[:top_k * 3]]
        return deduplicate_and_rerank(out, top_k)

    def generate(self, query: str, chunks: list[RetrievedChunk]) -> dict:
        return self._gen.generate(query, chunks)

    def answer(self, query: str, top_k: int = 4, expand_graph: bool = True,
               strategy: str | None = "semantic") -> dict:
        start = time.perf_counter()
        chunks = self.retrieve(query, top_k=top_k, expand_graph=expand_graph,
                               strategy=strategy)
        retrieval_s = time.perf_counter() - start
        gen_start = time.perf_counter()
        result = self.generate(query, chunks)
        result.update({"chunks": [c.to_dict() for c in chunks],
                       "retrieval_latency_s": round(retrieval_s, 4),
                       "generation_latency_s": round(
                           time.perf_counter() - gen_start, 4),
                       "total_latency_s": round(time.perf_counter() - start, 4),
                       "expand_graph": expand_graph, "strategy": strategy,
                       "top_k": top_k, "sub_questions": [],
                       "decomposition_error": None, "rerank_status": None})
        return result


def evaluate_context(qa: list[dict], embedder, llm=None,
                     settings: Settings = SETTINGS,
                     results_dir: Path | None = None,
                     limit: int = 200, generate_limit: int = 50,
                     generate: bool = True, compute_bertscore: bool = True,
                     configs=CONFIGS, entity_extractor=None) -> dict:
    """Retrieval metrics on `limit` questions (fast, no LLM), generation
    metrics (ROUGE-L/BERTScore) on the first `generate_limit` (local LLM is
    slow). Both resumable via separate checkpoints; merged aggregate reports
    both Ns. Writes the standard result files the UI reads."""
    questions, articles, report = build_context_corpus(qa)
    if not questions:
        raise ValueError("No usable PubMedQA rows (question+context) found.")
    results_dir = Path(results_dir or settings.results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    pipeline = ContextIndexPipeline(articles, embedder, llm=llm,
                                    settings=settings,
                                    entity_extractor=entity_extractor)
    gold = pipeline.gold_chunks_by_article()
    retrieval_qs = questions[:limit]

    # Incremental partial outputs (2026-12-20 fix): write the real scores
    # computed so far after every row, so the Model Evaluation page shows
    # progress during a long/interrupted run instead of "Not evaluated
    # yet" until the very end. Labelled partial in metadata; the final
    # write below overwrites with the complete aggregate.
    partial_ret_rows: list[dict] = []
    partial_gen_rows: list[dict] = []

    def _write_partial():
        from .status import merge_partial_evaluation
        agg, rows, progress = merge_partial_evaluation(
            partial_ret_rows, partial_gen_rows)
        if agg:
            write_evaluation_outputs(
                {"per_question": rows, "aggregate": agg,
                 "metadata": {"mode": "pubmedqa_context", "partial": True,
                              "progress": progress,
                              "eval_corpus": EVAL_CORPUS_NOTE}},
                results_dir)

    def _on_retrieval_row(row):
        partial_ret_rows.append(row)
        _write_partial()

    def _on_generation_row(row):
        partial_gen_rows.append(row)
        _write_partial()

    ret = evaluate(pipeline, retrieval_qs, gold,
                   results_dir / "evaluation_retrieval_checkpoint.jsonl",
                   configs=configs, top_k=10, generate_answers=False,
                   compute_bertscore=False, on_row=_on_retrieval_row)
    # Resumed rows are not re-emitted via on_row; seed partial state with
    # the full retrieval result before the slow generation phase.
    partial_ret_rows = list(ret["per_question"])
    _write_partial()
    aggregate = {name: dict(values)
                 for name, values in ret["aggregate"].items()}
    per_question = ret["per_question"]
    gen_meta = None
    if generate and generate_limit > 0:
        gen_qs = questions[:min(generate_limit, limit)]
        # Seed with already-completed generations from a previous run so
        # partial scores include resumed work, not only new rows.
        from .data import read_jsonl
        gen_ckpt = results_dir / "evaluation_generation_checkpoint.jsonl"
        if gen_ckpt.exists():
            partial_gen_rows = list(read_jsonl(gen_ckpt))
            _write_partial()
        gen = evaluate(pipeline, gen_qs, gold,
                       results_dir / "evaluation_generation_checkpoint.jsonl",
                       configs=configs, top_k=10, generate_answers=True,
                       generation_top_k=4,
                       compute_bertscore=compute_bertscore,
                       on_row=_on_generation_row)
        gen_meta = gen["metadata"]
        per_question = gen["per_question"]
        for name, values in gen["aggregate"].items():
            merged = aggregate.setdefault(name, {})
            for key in ("rouge_l", "bertscore_f1", "generation_latency_s"):
                merged[key] = values.get(key)
                merged.setdefault("metric_counts", {})[key] = \
                    values.get("metric_counts", {}).get(key, 0)
            merged["n_generate"] = values.get("n")
            merged["n_generate_evaluated"] = values.get("n_evaluated")
            if values.get("n_evaluated"):
                merged["status"] = "evaluated"
    for values in aggregate.values():
        values.setdefault("n_generate", 0)
    result = {"per_question": per_question, "aggregate": aggregate,
              "metadata": {"mode": "pubmedqa_context",
                           "eval_corpus": EVAL_CORPUS_NOTE,
                           "matching": report,
                           "entity_source": pipeline.entity_source,
                           "retrieval_n": len(retrieval_qs),
                           "generate_n": (min(generate_limit, limit)
                                          if generate else 0),
                           "index_articles": len(articles),
                           "index_chunks": {s: len(c) for s, c in
                                            pipeline.chunks.items()},
                           "retrieval": ret["metadata"],
                           "generation": gen_meta}}
    paths = write_evaluation_outputs(result, results_dir)
    result["paths"] = {k: str(v) for k, v in paths.items()}
    result["pipeline"] = pipeline
    result["questions"] = questions
    return result




