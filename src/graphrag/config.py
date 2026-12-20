"""Centralized settings. Secrets only from environment / .env, never hardcoded."""
from __future__ import annotations
import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

def _load_dotenv(path: Path = ROOT / ".env") -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))

_load_dotenv()

@dataclass
class Settings:
    neo4j_uri: str = field(default_factory=lambda: os.getenv("NEO4J_URI", "bolt://localhost:7687"))
    neo4j_user: str = field(default_factory=lambda: os.getenv("NEO4J_USER", "neo4j"))
    neo4j_password: str = field(default_factory=lambda: os.getenv("NEO4J_PASSWORD", ""))
    neo4j_database: str = field(default_factory=lambda: os.getenv("NEO4J_DATABASE", "neo4j"))
    embedding_model: str = field(default_factory=lambda: os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"))
    embedding_dim: int = 384
    scispacy_model: str = field(default_factory=lambda: os.getenv("SCISPACY_MODEL", "en_core_sci_sm"))
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "ollama"))  # openai|ollama
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    openai_model: str = field(default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    ollama_base_url: str = field(default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    ollama_model: str = field(default_factory=lambda: os.getenv("OLLAMA_MODEL", "llama3.1"))
    top_k: int = 4  # fewer evidence chunks = shorter prompt = faster answers
    ollama_num_predict: int = field(default_factory=lambda: int(os.getenv("OLLAMA_NUM_PREDICT", "350")))
    llm_temperature: float = 0.1
    similarity_threshold: float = 0.85
    chunk_token_limit: int = 100
    corpus_size: int = 5000
    random_seed: int = 42
    data_dir: Path = ROOT / "data"
    results_dir: Path = ROOT / "results"

    def validate(self) -> list[str]:
        errs = []
        if self.llm_provider not in {"openai", "ollama"}:
            errs.append(f"LLM_PROVIDER must be openai|ollama, got {self.llm_provider!r}")
        if not (1 <= self.top_k <= 50):
            errs.append("top_k must be 1..50")
        if not (0 < self.similarity_threshold <= 1):
            errs.append("similarity_threshold must be (0,1]")
        # corpus_size default 5000 is the PDF spec; an explicit override is
        # allowed but must be positive (see data.DEFAULT_CORPUS_SIZE).
        if self.corpus_size <= 0:
            errs.append(f"corpus_size must be positive, got {self.corpus_size}")
        if self.chunk_token_limit <= 0:
            errs.append(f"chunk_token_limit must be positive, got {self.chunk_token_limit}")
        if self.embedding_dim != 384:
            errs.append(f"embedding_dim must be 384 for all-MiniLM-L6-v2, "
                        f"got {self.embedding_dim}")
        return errs

    def public_dict(self) -> dict:
        """Safe for UI display: no secrets."""
        return {"neo4j_uri": self.neo4j_uri, "neo4j_user": self.neo4j_user,
                "neo4j_password_set": bool(self.neo4j_password),
                "embedding_model": self.embedding_model, "embedding_dim": self.embedding_dim,
                "scispacy_model": self.scispacy_model, "llm_provider": self.llm_provider,
                "openai_model": self.openai_model, "openai_key_set": bool(self.openai_api_key),
                "ollama_base_url": self.ollama_base_url, "ollama_model": self.ollama_model,
                "top_k": self.top_k, "similarity_threshold": self.similarity_threshold}

SETTINGS = Settings()




