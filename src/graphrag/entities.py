"""Biomedical entity extraction via SciSpacy en_core_sci_sm (lazy load)."""
from __future__ import annotations
from dataclasses import dataclass

@dataclass(frozen=True)
class Entity:
    name: str
    type: str = "ENTITY"
    def normalized(self) -> "Entity":
        return Entity(" ".join(self.name.lower().split()), self.type.upper())

class SciSpacyExtractor:
    def __init__(self, model: str = "en_core_sci_sm"):
        self.model = model; self._nlp = None
    def _load(self):
        if self._nlp is None:
            try:
                import spacy
            except ImportError as e:
                raise ImportError("pip install scispacy + en_core_sci_sm model (see README)") from e
            try:
                self._nlp = spacy.load(self.model)
            except OSError as e:
                raise ImportError(
                    f"SciSpacy model {self.model!r} not installed. Run: pip install "
                    "https://s3-us-west-2.amazonaws.com/ai2-s2-scispacy/releases/"
                    "v0.5.4/en_core_sci_sm-0.5.4.tar.gz") from e
        return self._nlp
    def extract(self, text: str) -> list[Entity]:
        if not text.strip():
            return []
        doc = self._load()(text)
        seen, out = set(), []
        for ent in doc.ents:
            e = Entity(ent.text.strip(), ent.label_ or "ENTITY").normalized()
            if len(e.name) > 2 and e.name not in seen:
                seen.add(e.name); out.append(e)
        return out
    def extract_batch(self, texts: list[str]) -> list[list[Entity]]:
        nlp = self._load()
        results = []
        for doc in nlp.pipe(texts, batch_size=32):
            seen, out = set(), []
            for ent in doc.ents:
                e = Entity(ent.text.strip(), ent.label_ or "ENTITY").normalized()
                if len(e.name) > 2 and e.name not in seen:
                    seen.add(e.name); out.append(e)
            results.append(out)
        return results
