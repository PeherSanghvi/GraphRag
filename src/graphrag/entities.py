"""Biomedical entity extraction via SciSpacy en_core_sci_sm (lazy load).

Audit notes: the original extractor lowercased every entity (losing display
forms like HbA1c / BRCA1) and filtered only on ``len > 2``, so punctuation
fragments, purely numeric spans and stopword-only spans became Entity nodes.
Filtering/normalization below is pure Python (no SciSpacy needed) and unit
tested in tests/test_audit_data.py.

Entity.name stays the canonical lowercase key (Neo4j MERGEs on it, so case
variants must collapse to one node); the preserved human-readable form lives
in Entity.display_name. Entity types are never invented: the model's own
label is kept, with "ENTITY" only as the fallback when the model gives none
(en_core_sci_sm's label is ENTITY).
"""
from __future__ import annotations
import re
from dataclasses import dataclass
from typing import Iterable

_WS = re.compile(r"\s+")
# Strip surrounding punctuation/brackets/quotes, keep internal - / . (IL-6, HbA1c)
_EDGE_PUNCT = " \t\r\n.,;:!?()[]{}\"'`<>|\\/*_+=~#@$%^&"
_NUMERIC = re.compile(r"^[+-]?[\d.,:%/x-]+$")  # 123, 2.5, 100%, 1/2, 3-5
_HAS_ALNUM = re.compile(r"[A-Za-z0-9]")

STOPWORDS = frozenset({
    "a", "an", "the", "and", "or", "of", "in", "on", "at", "to", "for",
    "with", "by", "from", "as", "is", "are", "was", "were", "be", "been",
    "being", "this", "that", "these", "those", "it", "its", "we", "our",
    "they", "their", "he", "she", "his", "her", "not", "no", "than", "then",
    "also", "however", "therefore", "thus", "but", "if", "when", "which",
    "who", "whom", "what", "all", "any", "each", "other", "more", "most",
    "such", "only", "over", "under", "between", "into", "after", "before",
    "during", "per", "via", "et", "al", "eg", "ie", "vs",
})

# Single generic words that are section/method scaffolding, not biomedical
# concepts. Deliberately conservative: multi-word spans containing these are
# kept, and concept words (patients, cells, treatment, disease...) are NOT
# filtered.
GENERIC_SINGLE = frozenset({
    "study", "studies", "result", "results", "method", "methods",
    "background", "conclusion", "conclusions", "objective", "objectives",
    "purpose", "aim", "aims", "introduction", "discussion", "abstract",
    "analysis", "analyses", "data", "group", "groups", "effect", "effects",
    "level", "levels", "using", "use", "used", "based", "significant",
    "significantly", "associated", "association", "compared", "comparison",
    "total", "mean", "median", "value", "values", "rate", "rates",
    "however", "also", "respectively", "approximately", "including",
})

def clean_display(text: str | None) -> str:
    """Human-readable form: whitespace collapsed, edge punctuation stripped,
    original case preserved (HbA1c stays HbA1c)."""
    if not text:
        return ""
    return _WS.sub(" ", str(text)).strip().strip(_EDGE_PUNCT).strip()

def normalize_entity_name(text: str | None) -> str:
    """Canonical dedupe/graph key: cleaned, lowercased, whitespace collapsed."""
    return clean_display(text).lower()

def is_valid_entity(text: str | None) -> bool:
    """Pure filter. Rejects isolated punctuation, purely numeric spans,
    stopword-only spans, generic single words and too-short fragments,
    without removing valid biomedical concepts (HIV, DNA, p53, IL-6,
    HbA1c, type 2 diabetes, vitamin D3 all pass)."""
    display = clean_display(text)
    if not display or not _HAS_ALNUM.search(display):
        return False  # empty / isolated punctuation
    key = display.lower()
    if _NUMERIC.match(key):
        return False  # purely numeric / percentage / range fragment
    words = key.split()
    if all(w.strip(_EDGE_PUNCT) in STOPWORDS for w in words):
        return False  # stopword-only span, e.g. "the", "in the", "et al"
    if len(words) == 1 and key in GENERIC_SINGLE:
        return False
    if len(key) < 2:
        return False
    if len(key) == 2:
        # Keep short concepts only when they look like acronyms/codes in the
        # original casing (IL, T2, D3); drop lowercase fragments ("ab", "mg"
        # as a bare unit is not a concept on its own).
        return display.isupper() or any(ch.isdigit() for ch in display)
    return True

@dataclass(frozen=True)
class Entity:
    name: str
    type: str = "ENTITY"
    display_name: str = ""
    def normalized(self) -> "Entity":
        display = clean_display(self.display_name) or clean_display(self.name)
        return Entity(normalize_entity_name(self.name),
                      (self.type or "ENTITY").upper(), display)

def _display_score(display: str) -> tuple[int, int]:
    """Prefer a display form with uppercase/acronym casing, then longer."""
    return (1 if any(ch.isupper() for ch in display) else 0, len(display))

def filter_entities(candidates: Iterable[Entity | tuple[str, str]]) -> list[Entity]:
    """Normalize, filter noise, dedupe case-insensitively. First-seen order
    is preserved; the canonical display form is upgraded to the best-cased
    variant seen (diabetes + Diabetes -> name 'diabetes', display 'Diabetes')."""
    by_key: dict[str, Entity] = {}
    order: list[str] = []
    for cand in candidates:
        raw = cand if isinstance(cand, Entity) else Entity(cand[0], cand[1] if len(cand) > 1 else "ENTITY")
        if not is_valid_entity(raw.display_name or raw.name):
            continue
        ent = raw.normalized()
        if ent.name not in by_key:
            by_key[ent.name] = ent
            order.append(ent.name)
        elif _display_score(ent.display_name) > _display_score(by_key[ent.name].display_name):
            prev = by_key[ent.name]
            by_key[ent.name] = Entity(prev.name, prev.type, ent.display_name)
    return [by_key[k] for k in order]

def entities_from_spans(spans: Iterable[tuple[str, str]]) -> list[Entity]:
    """Pure entry point used by the SciSpacy extractor; testable with fake spans."""
    return filter_entities(spans)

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
        return entities_from_spans((ent.text, ent.label_ or "ENTITY")
                                   for ent in doc.ents)
    def extract_batch(self, texts: list[str]) -> list[list[Entity]]:
        nlp = self._load()
        return [entities_from_spans((ent.text, ent.label_ or "ENTITY")
                                    for ent in doc.ents)
                for doc in nlp.pipe(texts, batch_size=32)]




