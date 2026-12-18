"""Phase 5 optimisation: query decomposition + GDS centrality re-ranking."""
from __future__ import annotations
import json, re, uuid
from .llm import LLMClient, LLMUnavailable
from .rag_pipeline import RetrievedChunk, deduplicate_and_rerank, validate_query

_COMPLEX = re.compile(r"\b(and|versus|vs\.?|compared?|difference|both|relationship between)\b", re.I)

def is_complex(query: str) -> bool:
    q = validate_query(query)
    return len(q.split()) > 18 or bool(_COMPLEX.search(q)) or q.count("?") > 1

def parse_subquestions(raw: str, original: str, max_sub: int = 4) -> list[str]:
    """Parse LLM output: JSON list preferred, else numbered/bulleted lines."""
    text = raw.strip()
    m = re.search(r"\[.*\]", text, re.S)
    if m:
        try:
            items = json.loads(m.group(0))
            subs = [str(x).strip() for x in items if str(x).strip()]
            if subs:
                return subs[:max_sub]
        except json.JSONDecodeError:
            pass
    subs = []
    for line in text.splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip()
        if len(line) > 10:
            subs.append(line)
    return subs[:max_sub] or [original]

def decompose_query(query: str, llm: LLMClient) -> list[str]:
    q = validate_query(query)
    if not is_complex(q):
        return [q]
    raw = llm.complete(
        "Break the biomedical research question into 2-4 self-contained sub-questions. "
        "Reply with ONLY a JSON list of strings.",
        q)
    return parse_subquestions(raw, q)

def retrieve_decomposed(pipeline, query: str, top_k: int = 5, expand_graph: bool = True,
                        strategy: str | None = "semantic", use_decomposition: bool = True) -> dict:
    subs = decompose_query(query, pipeline.llm) if use_decomposition else [validate_query(query)]
    all_chunks: list[RetrievedChunk] = []
    for sub in subs:
        all_chunks.extend(pipeline.retrieve(sub, top_k=top_k,
                                            expand_graph=expand_graph, strategy=strategy))
    return {"sub_questions": subs, "chunks": deduplicate_and_rerank(all_chunks, top_k)}

def gds_rerank(graph, chunks: list[RetrievedChunk], algorithm: str = "pagerank",
               alpha: float = 0.7) -> list[RetrievedChunk]:
    """Project retrieved Chunk-Entity subgraph in GDS, run PageRank/Betweenness,
    blend centrality with retrieval score. Falls back to input order (with scores
    unchanged) when GDS is unavailable or subgraph empty/disconnected.
    Temporary projection is always dropped."""
    if not chunks:
        return chunks
    if algorithm not in {"pagerank", "betweenness"}:
        raise ValueError("algorithm must be pagerank|betweenness")
    name = f"retrieved_{uuid.uuid4().hex[:12]}"
    ids = [c.chunk_id for c in chunks]
    try:
        graph.run(
            "MATCH (c:Chunk)-[:MENTIONS]->(e:Entity) WHERE c.chunk_id IN $ids "
            "WITH gds.graph.project($name, c, e, "
            "{relationshipType: 'MENTIONS'}, {undirectedRelationshipTypes: ['MENTIONS']}) AS g "
            "RETURN g.graphName AS name", ids=ids, name=name)
        proc = "gds.pageRank.stream" if algorithm == "pagerank" else "gds.betweenness.stream"
        rows = graph.run(
            f"CALL {proc}($name) YIELD nodeId, score "
            "WITH gds.util.asNode(nodeId) AS n, score WHERE n:Chunk "
            "RETURN n.chunk_id AS chunk_id, score", name=name)
    except Exception:
        return chunks  # GDS unavailable: honest fallback, ranking unchanged
    finally:
        try:
            graph.run("CALL gds.graph.drop($name, false) YIELD graphName RETURN graphName",
                      name=name)
        except Exception:
            pass
    centrality = {r["chunk_id"]: float(r["score"]) for r in rows}
    if not centrality:
        return chunks
    mx = max(centrality.values()) or 1.0
    for c in chunks:
        c.combined_score = round(alpha * c.combined_score +
                                 (1 - alpha) * (centrality.get(c.chunk_id, 0.0) / mx), 6)
    return sorted(chunks, key=lambda c: (-c.combined_score, c.chunk_id))
