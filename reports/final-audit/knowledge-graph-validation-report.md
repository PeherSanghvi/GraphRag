# Knowledge Graph Validation Report (19 Dec 2026)

Schema: Article{article_id,title,pub_date} -HAS_CHUNK-> Chunk{chunk_id,text,
embedding,strategy} -MENTIONS-> Entity{name,display_name,type};
Chunk -SEMANTIC_SIMILAR-> Chunk (cosine > 0.85, same strategy, canonical
direction). Vector index `chunk_embedding`, 384-d, cosine. Unique constraints
on article_id/chunk_id/entity name.

Audit fixes: stats() all-zeros bug (CALL subqueries; per-strategy/per-type
counts), validate_graph() integrity checks (orphans, duplicates, wrong
direction, wrong embedding dim, similar self-loops/score<=0.85/cross-strategy),
idempotent ingestion guards (normalized entity names, display_name persisted,
type upgrade-only, conflicting chunk_id raises), bounded NumPy SEMANTIC_SIMILAR
with prune for threshold changes, strategy-filtered expansion, entity_subgraph/
article_entities APIs.

Live state (her machine): 603,251 relationships, but SEMANTIC_SIMILAR = 0
(ingested with --skip-similar) and semantic chunks absent. Live integrity:
BLOCKED in VM; run `python scripts/ingest_graph.py --validate-only` locally.
