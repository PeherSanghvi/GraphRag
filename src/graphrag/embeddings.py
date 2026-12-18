"""Sentence-Transformers embeddings (all-MiniLM-L6-v2, 384-d). Lazy + cached."""
from __future__ import annotations
import math
from functools import lru_cache
from typing import Protocol, Sequence

EMBEDDING_DIM = 384

class Embedder(Protocol):
    def encode(self, texts: Sequence[str]) -> list[list[float]]: ...

class MiniLMEmbedder:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model_name = model_name
        self._model = None
    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as e:
                raise ImportError("pip install sentence-transformers (see requirements.txt)") from e
            self._model = SentenceTransformer(self.model_name)
        return self._model
    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        vecs = self._load().encode(list(texts), normalize_embeddings=True,
                                   show_progress_bar=False)
        out = [[float(x) for x in v] for v in vecs]
        for v in out:
            validate_embedding(v)
        return out

@lru_cache(maxsize=1)
def get_embedder(model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> MiniLMEmbedder:
    return MiniLMEmbedder(model_name)

def validate_embedding(vec: Sequence[float], dim: int = EMBEDDING_DIM) -> None:
    if len(vec) != dim:
        raise ValueError(f"embedding dim {len(vec)} != expected {dim}")

def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise ValueError("vector length mismatch")
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)); nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0
