# Chunking Comparison Report (19 Dec 2026)

Fixed: exactly 100 tokens, no overlap, no text loss (verified by tests).
Sentence: complete sentences merged to limit, order preserved, over-long
sentences split with index tagged; lowercase-start sentences merge with the
previous one (documented limitation, no loss). Semantic: MiniLM sentence
embeddings + HDBSCAN/agglomerative, every sentence exactly once, clusters
ordered by first sentence, noise = singletons; audit fixed over-limit semantic
chunks (single long sentence) via token-split preserving index/cluster.
All chunks now carry token_count; IDs `article::strategy::index` unique/stable.

Live counts (her machine): fixed 13,631, sentence 14,654, semantic built in
background earlier but NOT ingested — count NOT_VERIFIED. Chunk-count
differences per strategy affect Recall@k denominators; evaluation fairness
note documents this instead of hiding it.
