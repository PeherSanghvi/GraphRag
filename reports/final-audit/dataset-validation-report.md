# Dataset Validation Report (19 Dec 2026)

## Verified live counts (peher's machine, OpenCode report)
Articles 6,000 · Chunks 28,285 (fixed 13,631 + sentence 14,654; semantic NOT
ingested) · Entities 87,243 · Relationships 603,251 · Embedding dim 384.
PDF indicative targets (~5k chunks / ~10k entities) are NOT forced: with
100-token chunks over 6,000 abstracts, 28k chunks across two strategies is the
honest arithmetic, and entity count depends on SciSpacy output + filtering.

## Why 6,000 instead of 5,000? — root cause VERIFIED (19 Dec 2026)
Her local `download_data.py --validate-only` output: article_count 6000,
sources {scientific_papers/pubmed: 5000, pubmedqa/context: 1000}, no duplicate
IDs/abstracts. So 1,000 PubMedQA context records (the evaluation gold
articles) were merged into articles.jsonl locally on her machine; this code
never creates that source. Keeping them would bias evaluation, so peher
approved the correct path on 19 Dec 2026: **rebuild to exactly 5,000 corpus
abstracts**. Backups already exist on her machine
(`data\processed_backup_2026-12-19`, `data\chunks_backup_2026-12-19`).
Implemented: `scripts/repair_corpus.py` (dry-run default; --apply creates a
timestamped backup first, keeps exactly the 5,000 scientific_papers/pubmed
records, moves non-corpus records to removed_non_corpus_records.jsonl —
preserved, never deleted — validates, idempotent), validation errors now
name non-corpus sources + the repair command, guarded Neo4j graph reset
(`ingest_graph.py --reset-graph --confirm-reset-graph`, graph data only),
and ingestion refuses invalid corpora / stale chunk files so removed
QA-context articles cannot re-enter the graph. **Live rebuild still pending
on her machine** (graph still shows 6,000 articles, semantic 0); exact
commands in remaining-limitations.md. Tests: 153 passed, 6 skipped.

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
