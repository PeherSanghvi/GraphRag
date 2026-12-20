"""Sentence-Transformers embeddings (all-MiniLM-L6-v2, 384-d). Lazy + cached."""
from __future__ import annotations
import math
from functools import lru_cache
from typing import Protocol, Sequence

EMBEDDING_DIM = 384
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

class Embedder(Protocol):
    def encode(self, texts: Sequence[str]) -> list[list[float]]: ...

class MiniLMEmbedder:
    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.model_name = model_name
        self._model = None
    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as e:
                raise ImportError("pip install sentence-transformers (see requirements.txt)") from e
            model = SentenceTransformer(self.model_name)
            # Fail fast with a clear message if a different model is configured:
            # the Neo4j vector index is created for EMBEDDING_DIM dimensions.
            dim_fn = getattr(model, "get_sentence_embedding_dimension", None)
            if callable(dim_fn):
                dim = dim_fn()
                if dim is not None and int(dim) != EMBEDDING_DIM:
                    raise ValueError(
                        f"embedding model {self.model_name!r} produces {dim}-d "
                        f"vectors, expected {EMBEDDING_DIM}-d "
                        f"(all-MiniLM-L6-v2). Fix EMBEDDING_MODEL or rebuild "
                        "the Neo4j vector index for the new dimension.")
            self._model = model
        return self._model
    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        texts = list(texts)
        if not texts:
            return []  # never load the model just to encode nothing
        vecs = self._load().encode(texts, normalize_embeddings=True,
                                   show_progress_bar=False)
        out = [[float(x) for x in v] for v in vecs]
        validate_embeddings(out, expected_count=len(texts),
                            context=f"model {self.model_name!r}")
        return out

@lru_cache(maxsize=1)
def get_embedder(model_name: str = DEFAULT_MODEL) -> MiniLMEmbedder:
    return MiniLMEmbedder(model_name)

def validate_embedding(vec: Sequence[float], dim: int = EMBEDDING_DIM) -> None:
    if vec is None or len(vec) != dim:
        got = "None" if vec is None else len(vec)
        raise ValueError(f"embedding dim {got} != expected {dim} "
                         "(all-MiniLM-L6-v2 is 384-d; check EMBEDDING_MODEL)")
    for x in vec:
        if not isinstance(x, (int, float)) or not math.isfinite(float(x)):
            raise ValueError(f"embedding contains non-finite/non-numeric value {x!r}")

def validate_embeddings(vecs: Sequence[Sequence[float]],
                        dim: int = EMBEDDING_DIM,
                        expected_count: int | None = None,
                        context: str = "embedder") -> None:
    if expected_count is not None and len(vecs) != expected_count:
        raise ValueError(f"{context} returned {len(vecs)} embeddings for "
                         f"{expected_count} texts")
    for i, v in enumerate(vecs):
        try:
            validate_embedding(v, dim)
        except ValueError as e:
            raise ValueError(f"{context} embedding[{i}]: {e}") from e

def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b):
        raise ValueError(f"vector length mismatch: {len(a)} vs {len(b)}")
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)); nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0




