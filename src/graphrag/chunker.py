"""Three chunking strategies. Every chunk: article_id, chunk_id, text,
strategy, token_count, plus provenance (chunk_index, sentence_indices,
cluster_id for semantic). Chunk IDs are stable: article_id::strategy::index.

Audit fixes (2026-12-19): token_count recorded on every chunk (backward
compatible, recomputed from text); max_tokens validated; semantic chunking
now splits a single over-long sentence by tokens instead of silently
emitting a chunk over the limit, and validates embedder output count/dim.
"""
from __future__ import annotations
import re
from dataclasses import dataclass, asdict
from typing import Sequence
from .embeddings import Embedder, cosine_similarity, validate_embeddings

STRATEGIES = ("fixed", "sentence", "semantic")
# Sentence boundary: terminal punctuation + space + capital/digit/paren.
# Known limitation (kept deliberately, avoids splitting "e.g. metformin" /
# "U.S. patients"): a sentence starting lowercase is merged with the previous
# one. No text is ever lost either way; completeness is unit-tested.
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")

def tokenize(text: str) -> list[str]:
    return text.split()

def split_sentences(text: str) -> list[str]:
    text = " ".join(text.split())
    if not text:
        return []
    return [s.strip() for s in _SENT.split(text) if s.strip()]

def _check_max_tokens(max_tokens: int) -> None:
    if not isinstance(max_tokens, int) or max_tokens <= 0:
        raise ValueError(f"max_tokens must be a positive int, got {max_tokens!r}")

@dataclass
class Chunk:
    article_id: str
    chunk_id: str
    text: str
    strategy: str
    chunk_index: int = 0
    sentence_indices: tuple[int, ...] = ()
    cluster_id: int | None = None
    token_count: int = 0
    def __post_init__(self):
        # Always truthful, including for chunks rebuilt from old JSONL that
        # predates the token_count field.
        self.token_count = len(tokenize(self.text))
    def to_dict(self) -> dict:
        d = asdict(self); d["sentence_indices"] = list(self.sentence_indices); return d

def _mk(article_id, strategy, i, text, sent_idx=(), cluster=None) -> Chunk:
    return Chunk(article_id, f"{article_id}::{strategy}::{i}", text.strip(),
                 strategy, i, tuple(sent_idx), cluster)

def fixed_token_chunks(article_id: str, text: str, max_tokens: int = 100) -> list[Chunk]:
    """Exactly max_tokens tokens/chunk, no overlap, no text loss; only the
    final chunk may be shorter."""
    _check_max_tokens(max_tokens)
    toks = tokenize(text)
    return [_mk(article_id, "fixed", i // max_tokens, " ".join(toks[i:i + max_tokens]))
            for i in range(0, len(toks), max_tokens)] if toks else []

def sentence_boundary_chunks(article_id: str, text: str, max_tokens: int = 100) -> list[Chunk]:
    """Merge complete sentences in original order within the token limit.
    A single sentence over the limit is split by tokens into consecutive
    pieces, each tagged with that sentence's index (explicit, never dropped
    or truncated)."""
    _check_max_tokens(max_tokens)
    sents = split_sentences(text)
    chunks: list[Chunk] = []
    cur: list[str] = []; cur_idx: list[int] = []; cur_len = 0
    def flush():
        nonlocal cur, cur_idx, cur_len
        if cur:
            chunks.append(_mk(article_id, "sentence", len(chunks), " ".join(cur), cur_idx))
        cur, cur_idx, cur_len = [], [], 0
    for i, s in enumerate(sents):
        n = len(tokenize(s))
        if n > max_tokens:
            flush()
            for piece in fixed_token_chunks(article_id, s, max_tokens):
                chunks.append(_mk(article_id, "sentence", len(chunks), piece.text, (i,)))
            continue
        if cur and cur_len + n > max_tokens:
            flush()
        cur.append(s); cur_idx.append(i); cur_len += n
    flush()
    return chunks

def _cluster_labels(embeddings: list[list[float]], n_clusters: int) -> list[int]:
    """HDBSCAN if available, else sklearn Agglomerative, else pure-python greedy
    agglomerative (cosine) so core logic stays testable without heavy deps.
    Every input gets a label: HDBSCAN noise (-1) becomes singleton clusters,
    never dropped sentences."""
    if n_clusters <= 0:
        raise ValueError(f"n_clusters must be positive, got {n_clusters}")
    if not embeddings:
        return []
    if len(embeddings) <= n_clusters:
        return list(range(len(embeddings)))
    try:
        import hdbscan  # type: ignore
        labels = hdbscan.HDBSCAN(min_cluster_size=2, metric="cosine").fit_predict(embeddings)
        labels = [int(x) for x in labels]
        if len(labels) != len(embeddings) or all(x == -1 for x in labels):
            raise ValueError("unusable HDBSCAN labels")
        nxt = max(labels) + 1
        out = []
        for x in labels:
            if x == -1:
                out.append(nxt); nxt += 1
            else:
                out.append(x)
        return out
    except Exception:
        pass
    try:
        from sklearn.cluster import AgglomerativeClustering
        return [int(x) for x in AgglomerativeClustering(
            n_clusters=n_clusters, metric="cosine", linkage="average").fit_predict(embeddings)]
    except Exception:
        pass
    # Pure-python average-linkage agglomerative fallback
    clusters: list[list[int]] = [[i] for i in range(len(embeddings))]
    def sim(a: list[int], b: list[int]) -> float:
        return sum(cosine_similarity(embeddings[i], embeddings[j])
                   for i in a for j in b) / (len(a) * len(b))
    while len(clusters) > n_clusters:
        best, pair = -2.0, (0, 1)
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                s = sim(clusters[i], clusters[j])
                if s > best:
                    best, pair = s, (i, j)
        i, j = pair
        clusters[i] += clusters[j]; del clusters[j]
    labels = [0] * len(embeddings)
    for cid, members in enumerate(clusters):
        for m in members:
            labels[m] = cid
    return labels

def semantic_chunks(article_id: str, text: str, embedder: Embedder,
                    max_tokens: int = 100) -> list[Chunk]:
    """Embed sentences (384-d MiniLM), cluster semantically
    (HDBSCAN/agglomerative), emit chunks ordered by each cluster's first
    sentence, sentences in original order within a cluster. Every sentence
    appears exactly once across chunks (over-long sentences are token-split
    into pieces sharing their sentence index + cluster_id). An abstract of
    <=max_tokens total becomes a single chunk, cluster_id 0. A <=2-sentence
    abstract OVER the limit is token-split sentence by sentence (live bug
    2026-12-19: the old <=2-sentence shortcut emitted up to 345-token chunks
    on the real corpus); every emitted chunk is <=max_tokens."""
    _check_max_tokens(max_tokens)
    sents = split_sentences(text)
    if not sents:
        return []
    if len(tokenize(text)) <= max_tokens:
        return [_mk(article_id, "semantic", 0, " ".join(sents), range(len(sents)), 0)]
    if len(sents) <= 2:
        chunks: list[Chunk] = []
        for i, s in enumerate(sents):
            for piece in fixed_token_chunks(article_id, s, max_tokens):
                chunks.append(_mk(article_id, "semantic", len(chunks),
                                  piece.text, (i,), 0))
        return chunks
    embeddings = [list(e) for e in embedder.encode(sents)]
    validate_embeddings(embeddings, expected_count=len(sents),
                        context="semantic chunking embedder")
    n_clusters = max(2, min(len(sents), round(len(tokenize(text)) / max_tokens)))
    labels = _cluster_labels(embeddings, n_clusters)
    if len(labels) != len(sents):
        raise RuntimeError(f"clustering returned {len(labels)} labels for "
                           f"{len(sents)} sentences")
    groups: dict[int, list[int]] = {}
    for idx, lab in enumerate(labels):
        groups.setdefault(lab, []).append(idx)
    ordered = sorted(groups.items(), key=lambda kv: min(kv[1]))
    chunks: list[Chunk] = []
    for cluster_id, idxs in ordered:
        cur: list[int] = []; cur_len = 0
        def flush(idxs_to_flush: list[int]):
            if idxs_to_flush:
                chunks.append(_mk(article_id, "semantic", len(chunks),
                                  " ".join(sents[k] for k in idxs_to_flush),
                                  idxs_to_flush, cluster_id))
        for i in sorted(idxs):
            n = len(tokenize(sents[i]))
            if n > max_tokens:
                # Explicit handling: token-split the over-long sentence,
                # preserving its sentence index and cluster provenance.
                flush(cur); cur, cur_len = [], 0
                for piece in fixed_token_chunks(article_id, sents[i], max_tokens):
                    chunks.append(_mk(article_id, "semantic", len(chunks),
                                      piece.text, (i,), cluster_id))
                continue
            if cur and cur_len + n > max_tokens:
                flush(cur); cur, cur_len = [], 0
            cur.append(i); cur_len += n
        flush(cur)
    over = [c.chunk_id for c in chunks if c.token_count > max_tokens]
    if over:  # invariant: never emit an over-limit semantic chunk
        raise RuntimeError(f"semantic chunks over {max_tokens} tokens: {over}")
    return chunks

def chunk_article(article: dict, strategy: str, embedder: Embedder | None = None,
                  max_tokens: int = 100) -> list[Chunk]:
    text = article.get("abstract") or ""
    aid = article["article_id"]
    if strategy == "fixed":
        return fixed_token_chunks(aid, text, max_tokens)
    if strategy == "sentence":
        return sentence_boundary_chunks(aid, text, max_tokens)
    if strategy == "semantic":
        if embedder is None:
            raise ValueError("semantic chunking requires an embedder")
        return semantic_chunks(aid, text, embedder, max_tokens)
    raise ValueError(f"unknown strategy {strategy!r}; expected {STRATEGIES}")

def chunk_stats(chunks: Sequence[Chunk]) -> dict:
    lens = [c.token_count or len(tokenize(c.text)) for c in chunks]
    return {"chunk_count": len(chunks),
            "avg_chunk_tokens": round(sum(lens) / len(lens), 2) if lens else 0,
            "min_chunk_tokens": min(lens) if lens else 0,
            "max_chunk_tokens": max(lens) if lens else 0,
            "unique_chunk_ids": len({c.chunk_id for c in chunks}),
            "duplicate_chunk_ids": len(chunks) - len({c.chunk_id for c in chunks}),
            "articles": len({c.article_id for c in chunks}),
            "strategies": sorted({c.strategy for c in chunks})}




