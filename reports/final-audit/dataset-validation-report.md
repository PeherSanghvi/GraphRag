# Dataset Validation Report (19 Dec 2026)

## Verified live counts (peher's machine, OpenCode report)
Articles 6,000 · Chunks 28,285 (fixed 13,631 + sentence 14,654; semantic NOT
ingested) · Entities 87,243 · Relationships 603,251 · Embedding dim 384.
PDF indicative targets (~5k chunks / ~10k entities) are NOT forced: with
100-token chunks over 6,000 abstracts, 28k chunks across two strategies is the
honest arithmetic, and entity count depends on SciSpacy output + filtering.

## Why 6,000 instead of 5,000?
No code default produces 6,000 (all defaults were already 5,000; PubMedQA
contexts are never merged into the corpus). Two possible causes, distinguishable
only on her machine: (1) explicit `--corpus-size 6000` run, or (2) Neo4j MERGE
accumulation across re-ingests (ingestion never prunes absent articles).
Distinguish: if `data/processed/articles.jsonl` has 6,000 lines → cause 1;
5,000 lines but 6,000 Article nodes → cause 2. Commands in
remaining-limitations.md. **Deviation not silently "corrected"**: rebuilding to
exactly 5,000 needs her approval + Neo4j backup first (re-ingest alone will not
remove extra Articles).

## Fixes
Duplicate-abstract detection by normalized-text hash, deterministic IDs
(unchanged formula), `missing_fields` honesty (source has no title/pub_date/
PubMed ID — never fabricated), provenance manifest, resumable/atomic download,
`validate_corpus()` JSON report, build-time count gate.

## Provenance / limitation
`scientific_papers/pubmed` (alexaapo/scientific_papers): article/abstract/
section_names only, no PubMed ID/title/pub_date → PDF ID-filtering of PubMedQA
impossible as specified. Implemented: honest text-match evaluation reporting
real matched N. Dataset-alternative decision (ccdv/pubmed-summarization /
PubMedQA-context corpus / text-match only) remains peher's.
Live file/DB validation: NOT_VERIFIED in audit VM (empty data dirs, no Neo4j).
