# Entity Extraction Audit (19 Dec 2026)

Before: only `len>2` filter after lowercasing — punctuation fragments, purely
numeric spans, stopword-only spans became Entity nodes; display case destroyed.
After: pure testable normalization/filtering rejects isolated punctuation,
purely numeric, stopword-only, generic single words (study/results/methods…),
too-short fragments; keeps HIV, DNA, p53, IL-6, HbA1c, BRCA1, type 2 diabetes,
vitamin D3, COVID-19, patients/cells/treatment. Trade-off: bare 2-char
lowercase spans dropped (incl. units like "mg"); 2-char acronyms kept.
Entity.name = lowercase canonical MERGE key; display_name preserves best-cased
variant and is now persisted in Neo4j. Types never invented.
Live effect on her 87,243 entities: NOT_VERIFIED until rebuild/re-ingest —
no reduction estimate is claimed.
