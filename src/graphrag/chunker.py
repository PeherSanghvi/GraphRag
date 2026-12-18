"""Three chunking strategies. Every chunk: article_id, chunk_id, text, strategy."""
from __future__ import annotations
import re
from dataclasses import dataclass, asdict
from typing import Sequence
from .embeddings import Embedder, cosine_similarity

STRATEGIES = ("fixed", "sentence", "semantic")
_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")

def tokenize(text: str) -> list[str]:
    return text.split()

def split_sentences(text: str) -> list[str]:
    text = " ".join(text.split())
    if not text:
        return []
    return [s.strip() for s in _SENT.split(text) if s.strip()]

@dataclass
class Chunk:
    article_id: str
    chunk_id: str
    text: str
    strategy: str
    chunk_index: int = 0
    sentence_indices: tuple[int, ...] = ()
    cluster_id: int | None = None
    def to_dict(self) -> dict:
        d = asdict(self); d["sentence_indices"] = list(self.sentence_indices); return d

def _mk(article_id, strategy, i, text, sent_idx=(), cluster=None) -> Chunk:
    return Chunk(article_id, f"{article_id}::{strategy}::{i}", text.strip(),
                 strategy, i, tuple(sent_idx), cluster)

def fixed_token_chunks(article_id: str, text: str, max_tokens: int = 100) -> list[Chunk]:
    """100 tokens/chunk, no overlap."""
    toks = tokenize(text)
    return [_mk(article_id, "fixed", i // max_tokens, " ".join(toks[i:i + max_tokens]))
            for i in range(0, len(toks), max_tokens)] if toks else []

def sentence_boundary_chunks(article_id: str, text: str, max_tokens: int = 100) -> list[Chunk]:
    """Merge complete sentences within token limit; over-long sentence split by tokens."""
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
    agglomerative (cosine) so core logic stays testable without heavy deps."""
    if len(embeddings) <= n_clusters:
        return list(range(len(embeddings)))
    try:
        import hdbscan  # type: ignore
        labels = hdbscan.HDBSCAN(min_cluster_size=2, metric="cosine").fit_predict(embeddings)
        labels = [int(x) for x in labels]
        if all(x == -1 for x in labels):
            raise ValueError("all noise")
        # noise points (-1) become singleton clusters, never dropped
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
    """Embed sentences, cluster semantically, emit chunks in original sentence order.
    Short abstracts (<=2 sentences or <=max_tokens) become a single chunk."""
    sents = split_sentences(text)
    if not sents:
        return []
    if len(sents) <= 2 or len(tokenize(text)) <= max_tokens:
        return [_mk(article_id, "semantic", 0, " ".join(sents), range(len(sents)), 0)]
    embeddings = embedder.encode(sents)
    n_clusters = max(2, min(len(sents), round(len(tokenize(text)) / max_tokens)))
    labels = _cluster_labels([list(e) for e in embeddings], n_clusters)
    groups: dict[int, list[int]] = {}
    for idx, lab in enumerate(labels):
        groups.setdefault(lab, []).append(idx)
    # order clusters by first sentence occurrence; sentences keep original order
    ordered = sorted(groups.items(), key=lambda kv: min(kv[1]))
    chunks = []
    for cluster_id, idxs in ordered:
        idxs = sorted(idxs)
        # split an over-long cluster at sentence boundaries to respect token budget
        cur: list[int] = []; cur_len = 0
        for i in idxs:
            n = len(tokenize(sents[i]))
            if cur and cur_len + n > max_tokens:
                chunks.append(_mk(article_id, "semantic", len(chunks),
                                  " ".join(sents[k] for k in cur), cur, cluster_id))
                cur, cur_len = [], 0
            cur.append(i); cur_len += n
        if cur:
            chunks.append(_mk(article_id, "semantic", len(chunks),
                              " ".join(sents[k] for k in cur), cur, cluster_id))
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
    lens = [len(tokenize(c.text)) for c in chunks]
    return {"chunk_count": len(chunks),
            "avg_chunk_tokens": round(sum(lens) / len(lens), 2) if lens else 0,
            "min_chunk_tokens": min(lens) if lens else 0,
            "max_chunk_tokens": max(lens) if lens else 0,
            "unique_chunk_ids": len({c.chunk_id for c in chunks}),
            "articles": len({c.article_id for c in chunks})}
