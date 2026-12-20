"""Phase 5 optimisation: query decomposition + GDS centrality re-ranking.

Backend API for the UI toggles:
  retrieve_decomposed(pipeline, query, top_k=5, expand_graph=True,
                      strategy=None, use_decomposition=True)
      -> {"sub_questions": [...], "decomposed": bool,
          "decomposition_error": str|None, "chunks": [RetrievedChunk],
          "chunks_by_sub_question": {sub_question: [chunk_id, ...]}}
  answer_decomposed(pipeline, query, ...) -> pipeline.generate() result +
      chunks/sub_questions/latencies (one combined answer)
  gds_rerank_with_status(graph, chunks, algorithm="pagerank"|"betweenness",
                         alpha=0.7)
      -> (chunks, {"applied": bool, "algorithm": ..., "reason": str,
                   "centrality": {chunk_id: score}})
  gds_rerank(...) -> chunks only (back-compat wrapper)
RAGPipeline.answer(..., use_decomposition=..., rerank_algorithm=...) wires
both toggles end-to-end. Fallbacks are honest: decomposition failure falls
back to the original question, GDS failure returns the input ranking
unchanged, and both say so in their status fields.
"""
from __future__ import annotations
import json, re, time, uuid
from dataclasses import replace
from .rag_pipeline import RetrievedChunk, deduplicate_and_rerank, validate_query

_COMPLEX = re.compile(
    r"\b(versus|vs\.?|compared?|comparison|difference|both|relationship between|"
    r"how does .+ affect|effect of .+ on)\b", re.I)
_AND = re.compile(r"\band\b", re.I)


def is_complex(query: str) -> bool:
    """Heuristic: comparison/relationship phrasing, multiple questions, or a
    long multi-part question. A bare 'and' in a short question is not enough
    (nearly every biomedical question contains one)."""
    q = validate_query(query)
    if q.count("?") > 1 or _COMPLEX.search(q):
        return True
    words = len(q.split())
    return words > 18 or (words > 12 and bool(_AND.search(q)))


def parse_subquestions(raw: str, original: str, max_sub: int = 4) -> list[str]:
    """Parse LLM output: JSON list preferred, else numbered/bulleted lines.
    De-duplicated (case-insensitive), length-capped; falls back to the
    original question when nothing usable is parsed."""
    text = (raw or "").strip()
    candidates: list[str] = []
    m = re.search(r"\[.*\]", text, re.S)
    if m:
        try:
            items = json.loads(m.group(0))
            if isinstance(items, list):
                candidates = [str(x).strip().strip('"').strip() for x in items]
        except json.JSONDecodeError:
            candidates = []
    if not candidates:
        for line in text.splitlines():
            line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip().strip('"')
            if len(line) > 10:
                candidates.append(line)
    subs, seen = [], set()
    for cand in candidates:
        cand = " ".join(cand.split())[:500]
        key = cand.lower()
        if len(cand) >= 8 and key not in seen:
            seen.add(key)
            subs.append(cand)
    return subs[:max_sub] or [original]


def decompose_query_with_status(query: str, llm) -> dict:
    """{'sub_questions', 'decomposed', 'error'} — LLM failure falls back to
    the original question instead of failing the whole answer."""
    q = validate_query(query)
    if not is_complex(q):
        return {"sub_questions": [q], "decomposed": False, "error": None,
                "reason": "question not detected as complex"}
    try:
        raw = llm.complete(
            "Break the biomedical research question into 2-4 self-contained "
            "sub-questions. Reply with ONLY a JSON list of strings.", q)
    except Exception as e:
        return {"sub_questions": [q], "decomposed": False,
                "error": f"{type(e).__name__}: {e}"[:300],
                "reason": "decomposition LLM call failed; original question used"}
    subs = parse_subquestions(raw, q)
    return {"sub_questions": subs, "decomposed": len(subs) > 1 or subs != [q],
            "error": None, "reason": None}


def decompose_query(query: str, llm) -> list[str]:
    return decompose_query_with_status(query, llm)["sub_questions"]


def retrieve_decomposed(pipeline, query: str, top_k: int = 5,
                        expand_graph: bool = True,
                        strategy: str | None = None,
                        use_decomposition: bool = True) -> dict:
    """Retrieve independently per sub-question, then merge/dedup/re-rank.

    Merge guarantees representation: round-robin takes the best remaining
    chunk from each sub-question in turn before filling by combined score,
    so one sub-question cannot crowd out the others. strategy defaults to
    None (all strategies), matching RAGPipeline.retrieve — the previous
    'semantic' default made decomposition mode return nothing before
    semantic ingestion while normal mode worked."""
    q = validate_query(query)
    if use_decomposition:
        status = decompose_query_with_status(q, pipeline.llm)
        subs = status["sub_questions"]
    else:
        status = {"decomposed": False, "error": None}
        subs = [q]
    per_sub: dict[str, list[RetrievedChunk]] = {}
    all_chunks: list[RetrievedChunk] = []
    for sub in subs:
        found = pipeline.retrieve(sub, top_k=top_k, expand_graph=expand_graph,
                                  strategy=strategy)
        per_sub[sub] = found
        all_chunks.extend(found)
    if len(subs) <= 1:
        merged = deduplicate_and_rerank(all_chunks, top_k)
    else:
        # Score everything, then round-robin across sub-questions.
        scored = {c.chunk_id: c for c in
                  deduplicate_and_rerank(all_chunks, max(len(all_chunks), 1))}
        queues = [[c.chunk_id for c in per_sub[sub] if c.chunk_id in scored]
                  for sub in subs]
        chosen: list[str] = []
        while len(chosen) < top_k and any(queues):
            for queue in queues:
                while queue and queue[0] in chosen:
                    queue.pop(0)
                if queue and len(chosen) < top_k:
                    chosen.append(queue.pop(0))
        merged = sorted((scored[cid] for cid in chosen),
                        key=lambda c: (-c.combined_score, c.chunk_id))
    return {"sub_questions": subs, "decomposed": bool(status["decomposed"]),
            "decomposition_error": status["error"], "chunks": merged,
            "chunks_by_sub_question": {s: [c.chunk_id for c in cs]
                                       for s, cs in per_sub.items()}}


def answer_decomposed(pipeline, query: str, top_k: int = 5,
                      expand_graph: bool = True,
                      strategy: str | None = None) -> dict:
    """Decomposed retrieval + ONE combined answer to the original question,
    grounded in the merged evidence (sub-questions shown for transparency)."""
    start = time.perf_counter()
    out = retrieve_decomposed(pipeline, query, top_k=top_k,
                              expand_graph=expand_graph, strategy=strategy,
                              use_decomposition=True)
    retrieval_s = time.perf_counter() - start
    gen_start = time.perf_counter()
    result = pipeline.generate(query, out["chunks"])
    result.update({"chunks": [c.to_dict() for c in out["chunks"]],
                   "sub_questions": out["sub_questions"],
                   "decomposed": out["decomposed"],
                   "decomposition_error": out["decomposition_error"],
                   "chunks_by_sub_question": out["chunks_by_sub_question"],
                   "retrieval_latency_s": round(retrieval_s, 4),
                   "generation_latency_s": round(time.perf_counter() - gen_start, 4),
                   "expand_graph": expand_graph, "strategy": strategy,
                   "top_k": top_k})
    return result


def gds_rerank_with_status(graph, chunks: list[RetrievedChunk],
                           algorithm: str = "pagerank",
                           alpha: float = 0.7) -> tuple[list[RetrievedChunk], dict]:
    """Project the retrieved Chunk-Entity subgraph in GDS, run
    PageRank/Betweenness, blend centrality with the retrieval score:
        combined = alpha * combined + (1 - alpha) * (centrality / max)
    The projection treats MENTIONS as undirected. The temporary projection
    is always dropped. Input chunks are copied, never mutated, so toggling
    re-ranking cannot compound scores. Falls back to the input ranking
    (scores unchanged, applied=False, reason given) when GDS is unavailable,
    the subgraph is empty/disconnected, or centrality does not discriminate
    (all zero / all equal)."""
    if algorithm not in {"pagerank", "betweenness"}:
        raise ValueError("algorithm must be pagerank|betweenness")
    if not (0.0 <= alpha <= 1.0):
        raise ValueError("alpha must be in [0, 1]")
    status = {"applied": False, "algorithm": algorithm, "alpha": alpha,
              "reason": None, "centrality": {}}
    if not chunks:
        status["reason"] = "no chunks to re-rank"
        return chunks, status
    name = f"retrieved_{uuid.uuid4().hex[:12]}"
    ids = sorted({c.chunk_id for c in chunks})
    rows: list[dict] = []
    try:
        graph.run(
            "MATCH (c:Chunk)-[:MENTIONS]->(e:Entity) WHERE c.chunk_id IN $ids "
            "WITH gds.graph.project($name, c, e, "
            "{relationshipType: 'MENTIONS'}, "
            "{undirectedRelationshipTypes: ['MENTIONS']}) AS g "
            "RETURN g.graphName AS name", ids=ids, name=name)
        proc = "gds.pageRank.stream" if algorithm == "pagerank" \
            else "gds.betweenness.stream"
        rows = graph.run(
            f"CALL {proc}($name) YIELD nodeId, score "
            "WITH gds.util.asNode(nodeId) AS n, score WHERE n:Chunk "
            "RETURN n.chunk_id AS chunk_id, score", name=name)
    except Exception as e:
        status["reason"] = (f"GDS unavailable or projection failed "
                            f"({type(e).__name__}: {e}); ranking unchanged")[:400]
        return chunks, status
    finally:
        try:
            graph.run("CALL gds.graph.drop($name, false) "
                      "YIELD graphName RETURN graphName", name=name)
        except Exception:
            pass
    centrality = {r["chunk_id"]: float(r["score"]) for r in rows}
    status["centrality"] = centrality
    values = [centrality.get(c.chunk_id, 0.0) for c in chunks]
    if not centrality or max(values) <= 0.0:
        status["reason"] = ("empty/disconnected subgraph: no centrality "
                            "signal; ranking unchanged")
        return chunks, status
    if len(set(round(v, 12) for v in values)) == 1:
        status["reason"] = ("centrality identical for all chunks; "
                            "ranking unchanged")
        return chunks, status
    mx = max(values)
    out = []
    for c in chunks:
        cent = centrality.get(c.chunk_id, 0.0)
        out.append(replace(
            c, centrality_score=round(cent, 6),
            combined_score=round(alpha * c.combined_score
                                 + (1 - alpha) * (cent / mx), 6)))
    out.sort(key=lambda c: (-c.combined_score, c.chunk_id))
    status["applied"] = True
    status["reason"] = f"{algorithm} centrality blended with alpha={alpha}"
    return out, status


def gds_rerank(graph, chunks: list[RetrievedChunk], algorithm: str = "pagerank",
               alpha: float = 0.7) -> list[RetrievedChunk]:
    """Back-compat wrapper returning only the (possibly re-ranked) chunks."""
    ranked, _status = gds_rerank_with_status(graph, chunks, algorithm, alpha)
    return ranked




