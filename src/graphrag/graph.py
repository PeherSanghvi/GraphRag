"""Neo4j knowledge graph: schema, constraints, vector index, UNWIND ingestion.

Schema (PDF Phase 2):
  (:Article {article_id, title, pub_date})-[:HAS_CHUNK]->(:Chunk {chunk_id, text, embedding, strategy})
  (:Chunk)-[:MENTIONS]->(:Entity {name, type})
  (:Chunk)-[:SEMANTIC_SIMILAR {score}]->(:Chunk)   cosine > 0.85, same strategy,
                                                    single canonical direction
                                                    (lexicographically smaller chunk_id first;
                                                    treat as undirected when querying)

All queries parameterized. Driver imported lazily so unit tests need no Neo4j.
Ingestion is idempotent: MERGE on article_id / chunk_id / normalized entity
name and MERGE relationships, so re-ingesting the same files does not inflate
node or relationship counts (verified by validate_graph() counts locally).
"""
from __future__ import annotations
from typing import Sequence
from .config import Settings, SETTINGS
from .embeddings import cosine_similarity, validate_embedding

STRATEGIES = ("fixed", "sentence", "semantic")
EMBEDDING_DIM = 384
SIMILARITY_THRESHOLD = 0.85
# Hard cap on vector-index over-fetch while filtering by strategy (see
# vector_search). Far above this corpus (~28k chunks); prevents an unbounded
# fetch on a huge graph where a strategy is vanishingly rare.
MAX_VECTOR_FETCH = 100_000

CONSTRAINTS = [
    "CREATE CONSTRAINT article_id_unique IF NOT EXISTS FOR (a:Article) REQUIRE a.article_id IS UNIQUE",
    "CREATE CONSTRAINT chunk_id_unique IF NOT EXISTS FOR (c:Chunk) REQUIRE c.chunk_id IS UNIQUE",
    "CREATE CONSTRAINT entity_name_unique IF NOT EXISTS FOR (e:Entity) REQUIRE e.name IS UNIQUE",
]
INDEXES = [
    "CREATE INDEX chunk_strategy IF NOT EXISTS FOR (c:Chunk) ON (c.strategy)",
    "CREATE INDEX entity_type IF NOT EXISTS FOR (e:Entity) ON (e.type)",
]
VECTOR_INDEX = (
    "CREATE VECTOR INDEX chunk_embedding IF NOT EXISTS "
    "FOR (c:Chunk) ON (c.embedding) "
    "OPTIONS {indexConfig: {`vector.dimensions`: 384, "
    "`vector.similarity_function`: 'cosine'}}")

# Integrity checks: name -> (cypher returning one row {n}, severity).
# severity "error" fails validation; "warning" is reported but expected in
# some legitimate states (e.g. scientific_papers has no title/pub_date, and
# articles exist before their chunks are ingested).
INTEGRITY_QUERIES: dict[str, tuple[str, str]] = {
    "orphan_chunks_no_article": (
        "MATCH (c:Chunk) WHERE NOT (:Article)-[:HAS_CHUNK]->(c) RETURN count(c) AS n",
        "error"),
    "chunks_with_multiple_articles": (
        "MATCH (a:Article)-[:HAS_CHUNK]->(c:Chunk) WITH c, count(DISTINCT a) AS k "
        "WHERE k > 1 RETURN count(c) AS n", "error"),
    "duplicate_chunk_ids": (
        "MATCH (c:Chunk) WITH c.chunk_id AS id, count(*) AS k WHERE k > 1 "
        "RETURN count(id) AS n", "error"),
    "chunks_missing_id_text_strategy_or_embedding": (
        "MATCH (c:Chunk) WHERE c.chunk_id IS NULL OR c.text IS NULL OR trim(c.text) = '' "
        "OR c.strategy IS NULL OR NOT c.strategy IN ['fixed', 'sentence', 'semantic'] "
        "OR c.embedding IS NULL RETURN count(c) AS n", "error"),
    "embeddings_wrong_dimension": (
        "MATCH (c:Chunk) WHERE c.embedding IS NOT NULL AND size(c.embedding) <> 384 "
        "RETURN count(c) AS n", "error"),
    "duplicate_entity_names_case_insensitive": (
        "MATCH (e:Entity) WITH toLower(e.name) AS nm, count(*) AS k WHERE k > 1 "
        "RETURN count(nm) AS n", "error"),
    "entities_missing_name_or_type": (
        "MATCH (e:Entity) WHERE e.name IS NULL OR trim(e.name) = '' OR e.type IS NULL "
        "RETURN count(e) AS n", "error"),
    "has_chunk_wrong_direction": (
        "MATCH (:Chunk)-[r:HAS_CHUNK]->(:Article) RETURN count(r) AS n", "error"),
    "mentions_wrong_direction": (
        "MATCH (:Entity)-[r:MENTIONS]->(:Chunk) RETURN count(r) AS n", "error"),
    "duplicate_has_chunk_relationships": (
        "MATCH (a:Article)-[r:HAS_CHUNK]->(c:Chunk) WITH a, c, count(r) AS k "
        "WHERE k > 1 RETURN count(c) AS n", "error"),
    "duplicate_mentions_relationships": (
        "MATCH (c:Chunk)-[r:MENTIONS]->(e:Entity) WITH c, e, count(r) AS k "
        "WHERE k > 1 RETURN count(c) AS n", "error"),
    "similar_self_loops": (
        "MATCH (c:Chunk)-[r:SEMANTIC_SIMILAR]->(c) RETURN count(r) AS n", "error"),
    "similar_score_missing_or_not_above_0_85": (
        "MATCH (:Chunk)-[r:SEMANTIC_SIMILAR]->(:Chunk) "
        "WHERE r.score IS NULL OR r.score <= 0.85 RETURN count(r) AS n", "error"),
    "similar_cross_strategy": (
        "MATCH (a:Chunk)-[r:SEMANTIC_SIMILAR]->(b:Chunk) "
        "WHERE a.strategy <> b.strategy RETURN count(r) AS n", "error"),
    "similar_both_directions": (
        "MATCH (a:Chunk)-[:SEMANTIC_SIMILAR]->(b:Chunk) "
        "WHERE (b)-[:SEMANTIC_SIMILAR]->(a) AND a.chunk_id < b.chunk_id "
        "RETURN count(a) AS n", "error"),
    "duplicate_similar_relationships": (
        "MATCH (a:Chunk)-[r:SEMANTIC_SIMILAR]->(b:Chunk) WITH a, b, count(r) AS k "
        "WHERE k > 1 RETURN count(a) AS n", "error"),
    "articles_without_chunks": (
        "MATCH (a:Article) WHERE NOT (a)-[:HAS_CHUNK]->(:Chunk) RETURN count(a) AS n",
        "warning"),
    "entities_without_mentions": (
        "MATCH (e:Entity) WHERE NOT (:Chunk)-[:MENTIONS]->(e) RETURN count(e) AS n",
        "warning"),
    "articles_missing_title_or_pub_date": (
        "MATCH (a:Article) WHERE a.title IS NULL OR a.pub_date IS NULL "
        "RETURN count(a) AS n", "warning"),
}


def integrity_report(counts: dict[str, int]) -> dict:
    """Pure helper: turn {check_name: count} into a validation verdict."""
    checks, violations, warnings = [], [], []
    for name, (_q, severity) in INTEGRITY_QUERIES.items():
        n = int(counts.get(name, 0))
        ok = n == 0
        checks.append({"check": name, "count": n, "ok": ok, "severity": severity})
        if not ok and severity == "error":
            violations.append(name)
        elif not ok:
            warnings.append(name)
    return {"ok": not violations, "checks": checks,
            "violations": violations, "warnings": warnings}


def _check_batch(batch: int) -> None:
    if not isinstance(batch, int) or isinstance(batch, bool) or batch < 1:
        raise ValueError("batch must be a positive integer")


def _check_limit(limit: int, name: str = "limit", maximum: int = 1000) -> None:
    if not isinstance(limit, int) or isinstance(limit, bool) or not (1 <= limit <= maximum):
        raise ValueError(f"{name} must be an integer in 1..{maximum}")


def normalize_entity_name(name) -> str:
    return " ".join(str(name or "").lower().split())


_NUMPY_PROBE: list = []  # cached probe result: [module] or [None]


def _import_numpy_safely():
    """Import numpy, probing in a subprocess first. A broken numpy binary
    can crash the interpreter on import (bus error under memory pressure),
    which no try/except can catch; the probe keeps that failure contained
    so the pure-Python fallback can run instead."""
    if _NUMPY_PROBE:
        return _NUMPY_PROBE[0]
    module = None
    try:
        import subprocess, sys
        probe = subprocess.run([sys.executable, "-c", "import numpy"],
                               capture_output=True, timeout=60)
        if probe.returncode == 0:
            import numpy
            module = numpy
    except Exception:
        module = None
    _NUMPY_PROBE.append(module)
    return module


def find_similar_pairs(chunks: Sequence[dict],
                       embeddings: Sequence[Sequence[float]],
                       threshold: float = SIMILARITY_THRESHOLD,
                       max_chunks: int = 30_000) -> list[dict]:
    """All same-strategy chunk pairs with cosine > threshold (strictly).

    Cost is O(n^2 * d) pair comparisons. With numpy (in requirements.txt) the
    comparison is blocked matrix multiplication: ~14.6k sentence chunks is
    ~107M pairs but only ~14.6k x 384 normalized floats, which runs in
    minutes on a laptop. Without numpy the pure-Python fallback is only
    allowed for small inputs (<= 2,500 chunks); larger inputs raise instead
    of silently running for hours. Pairs are returned in canonical direction
    (smaller chunk_id first) so re-runs MERGE the same single edge.
    """
    if len(chunks) != len(embeddings):
        raise ValueError("chunks/embeddings length mismatch")
    if not (0.0 < threshold < 1.0):
        raise ValueError("threshold must be in (0, 1)")
    if len(chunks) > max_chunks:
        raise ValueError(
            f"{len(chunks)} chunks exceeds max_chunks={max_chunks} for the "
            f"O(n^2) SEMANTIC_SIMILAR pass (~{len(chunks) ** 2 // 2:,} pairs). "
            "Raise max_chunks explicitly if the machine can take it, or use "
            "vector-index kNN per chunk instead.")
    ids = [c["chunk_id"] for c in chunks]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate chunk_id in input; SEMANTIC_SIMILAR pairs would be ambiguous")
    for emb in embeddings:
        validate_embedding(emb)
    pairs: list[dict] = []

    def add(i: int, j: int, sim: float) -> None:
        a, b = sorted((ids[i], ids[j]))
        pairs.append({"a": a, "b": b, "score": round(float(sim), 6)})

    np = _import_numpy_safely()
    if np is not None and chunks:
        mat = np.asarray(embeddings, dtype=np.float64)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0  # zero vectors get similarity 0, never NaN
        mat = mat / norms
        strategies = [c["strategy"] for c in chunks]
        block = 512
        for start in range(0, len(chunks), block):
            sims = mat[start:start + block] @ mat.T
            for offset in range(sims.shape[0]):
                i = start + offset
                row = sims[offset]
                for j in range(i + 1, len(chunks)):
                    if strategies[i] == strategies[j] and row[j] > threshold:
                        add(i, j, float(row[j]))
    else:
        if len(chunks) > 2_500:
            raise RuntimeError(
                "numpy is unavailable/broken and the pure-Python "
                f"SEMANTIC_SIMILAR pass over {len(chunks)} chunks "
                f"(~{len(chunks) ** 2 // 2:,} pairs) would take far too long. "
                "Fix the numpy install (pip install -r requirements.txt) first.")
        # Pre-normalize once; sum(map(mul)) keeps the inner loop in C.
        import math, operator
        normalized = []
        for emb in embeddings:
            norm = math.sqrt(sum(float(x) * float(x) for x in emb)) or 1.0
            normalized.append([float(x) / norm for x in emb])
        for i in range(len(chunks)):
            for j in range(i + 1, len(chunks)):
                if chunks[i]["strategy"] != chunks[j]["strategy"]:
                    continue
                sim = sum(map(operator.mul, normalized[i], normalized[j]))
                if sim > threshold:
                    add(i, j, sim)
    pairs.sort(key=lambda p: (p["a"], p["b"]))
    return pairs


class GraphStore:
    def __init__(self, settings: Settings = SETTINGS, driver=None):
        self.settings = settings
        self._driver = driver
        self._count_cache: dict = {}  # (strategy) -> (total, matching, ts)

    @property
    def driver(self):
        if self._driver is None:
            try:
                from neo4j import GraphDatabase
            except ImportError as e:
                raise ImportError("pip install neo4j (see requirements.txt)") from e
            if not self.settings.neo4j_password:
                raise ConnectionError("NEO4J_PASSWORD not set (see .env.example)")
            self._driver = GraphDatabase.driver(
                self.settings.neo4j_uri,
                auth=(self.settings.neo4j_user, self.settings.neo4j_password))
        return self._driver

    def close(self):
        if self._driver is not None:
            self._driver.close()
            self._driver = None

    def run(self, query: str, **params) -> list[dict]:
        with self.driver.session(database=self.settings.neo4j_database) as s:
            return [dict(r) for r in s.run(query, **params)]

    def ping(self) -> dict:
        rows = self.run("RETURN 1 AS ok")
        return {"connected": bool(rows and rows[0]["ok"] == 1),
                "uri": self.settings.neo4j_uri,
                "database": self.settings.neo4j_database}

    def plugin_status(self) -> dict:
        """APOC/GDS presence with versions. A connection failure is reported in
        'errors' instead of masquerading as 'plugin missing'."""
        status: dict = {"apoc": False, "gds": False, "apoc_version": None,
                        "gds_version": None, "errors": {}}
        for name in ("apoc", "gds"):
            try:
                rows = self.run(f"RETURN {name}.version() AS v")
                status[name] = True
                status[f"{name}_version"] = rows[0]["v"] if rows else None
            except Exception as e:  # plugin missing OR server unreachable
                status["errors"][name] = f"{type(e).__name__}: {e}"[:300]
        return status

    def create_schema(self) -> dict:
        for q in CONSTRAINTS + INDEXES + [VECTOR_INDEX]:
            self.run(q)
        return {"constraints": ["article_id_unique", "chunk_id_unique",
                                "entity_name_unique"],
                "indexes": ["chunk_strategy", "entity_type"],
                "vector_index": "chunk_embedding"}

    def schema_status(self) -> dict:
        """What schema objects actually exist (names + vector index state)."""
        try:
            constraints = [r["name"] for r in self.run(
                "SHOW CONSTRAINTS YIELD name RETURN name")]
            indexes = self.run(
                "SHOW INDEXES YIELD name, type, state RETURN name, type, state")
        except Exception as e:
            return {"available": False, "error": f"{type(e).__name__}: {e}"[:300]}
        vector = [i for i in indexes if i.get("name") == "chunk_embedding"]
        return {"available": True, "constraints": sorted(constraints),
                "indexes": sorted(i["name"] for i in indexes),
                "vector_index": vector[0] if vector else None}

    # ------------------------------------------------------------- ingestion
    def ingest_articles(self, articles: Sequence[dict], batch: int = 500) -> int:
        """Idempotent. Duplicate article_ids in the input are de-duplicated
        (first non-null title/pub_date wins) and re-ingestion never overwrites
        a stored title/pub_date with NULL. Returns unique articles ingested."""
        _check_batch(batch)
        by_id: dict[str, dict] = {}
        for a in articles:
            aid = str(a.get("article_id") or "").strip()
            if not aid:
                raise ValueError("article without article_id cannot be ingested")
            row = by_id.setdefault(aid, {"article_id": aid, "title": None,
                                         "pub_date": None})
            if row["title"] is None and a.get("title"):
                row["title"] = a["title"]
            if row["pub_date"] is None and a.get("pub_date"):
                row["pub_date"] = a["pub_date"]
        rows = list(by_id.values())
        q = ("UNWIND $rows AS row MERGE (a:Article {article_id: row.article_id}) "
             "SET a.title = coalesce(row.title, a.title), "
             "a.pub_date = coalesce(row.pub_date, a.pub_date)")
        for i in range(0, len(rows), batch):
            self.run(q, rows=rows[i:i + batch])
        return len(rows)

    def ingest_chunks(self, chunks: Sequence[dict],
                      embeddings: Sequence[Sequence[float]],
                      entities_per_chunk: Sequence[Sequence] | None = None,
                      batch: int = 200) -> int:
        """Idempotent UNWIND ingestion of chunks + HAS_CHUNK + entities +
        MENTIONS. MERGE keys: chunk_id (which embeds the strategy, e.g.
        'sp_x::semantic::0', so strategies never collide), normalized entity
        name. Identical duplicate chunk rows are de-duplicated; the same
        chunk_id with different article/strategy/text raises instead of
        silently overwriting. Chunks with zero entities are still ingested
        (entity rows are a separate UNWIND, so an empty entity list cannot
        drop the chunk row). Returns unique chunks ingested."""
        _check_batch(batch)
        if len(chunks) != len(embeddings):
            raise ValueError("chunks/embeddings length mismatch")
        if entities_per_chunk is not None and len(entities_per_chunk) != len(chunks):
            raise ValueError("chunks/entities_per_chunk length mismatch")
        rows_by_id: dict[str, dict] = {}
        entity_rows: dict[tuple[str, str], dict] = {}
        for idx, (c, emb) in enumerate(zip(chunks, embeddings)):
            validate_embedding(emb)
            chunk_id = str(c.get("chunk_id") or "").strip()
            article_id = str(c.get("article_id") or "").strip()
            strategy = c.get("strategy")
            text = str(c.get("text") or "").strip()
            if not chunk_id or not article_id:
                raise ValueError(f"chunk at index {idx} missing chunk_id/article_id")
            if strategy not in STRATEGIES:
                raise ValueError(f"chunk {chunk_id}: unknown strategy {strategy!r}, "
                                 f"expected one of {STRATEGIES}")
            if not text:
                raise ValueError(f"chunk {chunk_id}: empty text")
            row = {"article_id": article_id, "chunk_id": chunk_id, "text": text,
                   "strategy": strategy, "embedding": [float(x) for x in emb]}
            existing = rows_by_id.get(chunk_id)
            if existing is not None:
                if (existing["article_id"], existing["strategy"], existing["text"]) != \
                        (article_id, strategy, text):
                    raise ValueError(
                        f"conflicting duplicate chunk_id {chunk_id}: same id with "
                        "different article/strategy/text")
            else:
                rows_by_id[chunk_id] = row
            if entities_per_chunk:
                for e in entities_per_chunk[idx]:
                    raw_name = e.name if hasattr(e, "name") else e.get("name")
                    raw_type = e.type if hasattr(e, "type") else e.get("type", "ENTITY")
                    raw_display = (getattr(e, "display_name", "") if hasattr(e, "name")
                                   else e.get("display_name", ""))
                    name = normalize_entity_name(raw_name)
                    if not name:
                        continue
                    display = " ".join(str(raw_display or "").split()) or name
                    etype = str(raw_type or "ENTITY").strip().upper() or "ENTITY"
                    key = (chunk_id, name)
                    prev = entity_rows.get(key)
                    # Prefer a specific type over the generic ENTITY placeholder;
                    # keep the best-cased display form seen for this chunk.
                    if prev is None or (prev["type"] == "ENTITY" and etype != "ENTITY"):
                        entity_rows[key] = {"chunk_id": chunk_id, "name": name,
                                            "type": etype, "display_name": display}
                    elif prev["display_name"] == name and display != name:
                        prev["display_name"] = display
        rows = list(rows_by_id.values())
        q_chunks = ("UNWIND $rows AS row "
                    "MERGE (a:Article {article_id: row.article_id}) "
                    "MERGE (c:Chunk {chunk_id: row.chunk_id}) "
                    "SET c.text = row.text, c.strategy = row.strategy, "
                    "c.embedding = row.embedding "
                    "MERGE (a)-[:HAS_CHUNK]->(c)")
        for i in range(0, len(rows), batch):
            self.run(q_chunks, rows=rows[i:i + batch])
        # Entity type: set on create; on match only upgrade a generic/missing
        # type, so re-ingestion order cannot flip-flop an entity's type.
        q_entities = ("UNWIND $rows AS row "
                      "MATCH (c:Chunk {chunk_id: row.chunk_id}) "
                      "MERGE (e:Entity {name: row.name}) "
                      "ON CREATE SET e.type = row.type, e.display_name = row.display_name "
                      "ON MATCH SET e.type = CASE WHEN e.type IS NULL OR e.type = 'ENTITY' "
                      "THEN row.type ELSE e.type END, "
                      "e.display_name = CASE WHEN e.display_name IS NULL "
                      "OR e.display_name = e.name THEN row.display_name "
                      "ELSE e.display_name END "
                      "MERGE (c)-[:MENTIONS]->(e)")
        ent_rows = list(entity_rows.values())
        for i in range(0, len(ent_rows), batch):
            self.run(q_entities, rows=ent_rows[i:i + batch])
        return len(rows)

    def prune_semantic_similar(self, strategies: Sequence[str] | None = None) -> int:
        """Delete existing SEMANTIC_SIMILAR edges (optionally only for the
        given strategies). Use before re-creating edges with a new threshold,
        otherwise stale below-threshold edges survive. Returns edges deleted."""
        if strategies:
            unknown = set(strategies) - set(STRATEGIES)
            if unknown:
                raise ValueError(f"unknown strategies {sorted(unknown)}")
            where = "WHERE a.strategy IN $strategies"
            params = {"strategies": list(strategies)}
        else:
            where, params = "", {}
        rows = self.run(f"MATCH (a:Chunk)-[r:SEMANTIC_SIMILAR]->(:Chunk) {where} "
                        "RETURN count(r) AS n", **params)
        n = int(rows[0]["n"]) if rows else 0
        if n:
            self.run(f"MATCH (a:Chunk)-[r:SEMANTIC_SIMILAR]->(:Chunk) {where} DELETE r",
                     **params)
        return n

    def reset_graph_data(self, confirm: bool = False,
                         batch: int = 1000) -> dict:
        """Delete ALL Article/Chunk/Entity graph data (batched DETACH DELETE).

        For rebuilding after a corpus repair: ingestion MERGEs and never
        prunes, so stale articles/chunks/entities from the old corpus would
        otherwise survive forever. Guarded: refuses unless confirm=True
        (the CLI requires an explicit --confirm-reset-graph flag) and the
        caller must back up/export Neo4j first — this is not undoable.
        Only graph data is deleted: schema constraints/indexes stay, and
        credentials/.env are never touched. Returns before/after counts."""
        if not confirm:
            raise ValueError(
                "reset_graph_data refused: pass confirm=True only after a "
                "Neo4j backup/export (CLI: --reset-graph "
                "--confirm-reset-graph). Nothing was deleted.")
        _check_batch(batch)
        before = self.stats()
        deleted = {}
        for label in ("Chunk", "Entity", "Article"):
            total = 0
            while True:
                rows = self.run(f"MATCH (n:{label}) RETURN count(n) AS n")
                remaining = int(rows[0]["n"]) if rows else 0
                if remaining == 0:
                    break
                self.run(f"MATCH (n:{label}) WITH n LIMIT $batch "
                         "DETACH DELETE n", batch=batch)
                total += min(batch, remaining)
            deleted[label] = total
        return {"before": before, "deleted": deleted, "after": self.stats()}

    def create_semantic_similar(self, chunks: Sequence[dict],
                                embeddings: Sequence[Sequence[float]],
                                threshold: float = SIMILARITY_THRESHOLD,
                                batch: int = 500, max_chunks: int = 30_000,
                                prune_existing: bool = False) -> int:
        """Create SEMANTIC_SIMILAR edges (cosine > threshold, same strategy).

        Bounded: refuses inputs above max_chunks (see find_similar_pairs for
        the O(n^2) cost). Idempotent: canonical pair direction + MERGE, so a
        re-run updates scores instead of duplicating edges. With
        prune_existing=True, old edges for the input strategies are deleted
        first (needed when the threshold changed). Returns pair count."""
        _check_batch(batch)
        pairs = find_similar_pairs(chunks, embeddings, threshold, max_chunks)
        if prune_existing:
            self.prune_semantic_similar(sorted({c["strategy"] for c in chunks}))
        q = ("UNWIND $rows AS row "
             "MATCH (a:Chunk {chunk_id: row.a}), (b:Chunk {chunk_id: row.b}) "
             "MERGE (a)-[r:SEMANTIC_SIMILAR]->(b) SET r.score = row.score")
        for i in range(0, len(pairs), batch):
            self.run(q, rows=pairs[i:i + batch])
        return len(pairs)

    # ----------------------------------------------------------------- stats
    def stats(self) -> dict:
        """Real counts from Cypher. CALL subqueries each return exactly one
        row, so an empty/partial graph reports true zeros per label instead
        of collapsing to an all-zero fallback. Includes per-strategy chunk
        counts, per-type relationship counts and unique entity names."""
        rows = self.run(
            "CALL { MATCH (a:Article) RETURN count(a) AS articles } "
            "CALL { MATCH (c:Chunk) RETURN count(c) AS chunks } "
            "CALL { MATCH (e:Entity) RETURN count(e) AS entities, "
            "count(DISTINCT e.name) AS unique_entities } "
            "CALL { MATCH ()-[r]->() RETURN count(r) AS relationships } "
            "RETURN articles, chunks, entities, unique_entities, relationships")
        base = rows[0] if rows else {"articles": 0, "chunks": 0, "entities": 0,
                                     "unique_entities": 0, "relationships": 0}
        by_strategy = {s: 0 for s in STRATEGIES}
        for r in self.run("MATCH (c:Chunk) RETURN c.strategy AS strategy, "
                          "count(c) AS n"):
            by_strategy[r["strategy"]] = int(r["n"])
        by_rel = {"HAS_CHUNK": 0, "MENTIONS": 0, "SEMANTIC_SIMILAR": 0}
        for r in self.run("MATCH ()-[r]->() RETURN type(r) AS rel_type, count(r) AS n"):
            by_rel[r["rel_type"]] = int(r["n"])
        return {"articles": int(base["articles"]), "chunks": int(base["chunks"]),
                "entities": int(base["entities"]),
                "unique_entities": int(base["unique_entities"]),
                "relationships": int(base["relationships"]),
                "chunks_by_strategy": by_strategy,
                "relationships_by_type": by_rel}

    def validate_graph(self, expected: dict | None = None,
                       include_plugins: bool = True,
                       include_schema: bool = True) -> dict:
        """Counts + integrity checks, usable locally after ingestion:
            python scripts/ingest_graph.py --validate-only
        'ok' means no error-severity integrity violations (and expected
        counts match, if given). 'ready' means articles+chunks exist.
        Raises if Neo4j is unreachable (caller reports BLOCKED)."""
        counts = self.stats()
        raw = {}
        for name, (query, _sev) in INTEGRITY_QUERIES.items():
            rows = self.run(query)
            raw[name] = int(rows[0]["n"]) if rows else 0
        report = integrity_report(raw)
        result = {"ok": report["ok"],
                  "ready": counts["articles"] > 0 and counts["chunks"] > 0,
                  "counts": counts, "integrity": report["checks"],
                  "violations": report["violations"],
                  "warnings": report["warnings"]}
        if expected:
            comparison = {k: {"expected": v, "actual": counts.get(k),
                              "match": counts.get(k) == v}
                          for k, v in expected.items()}
            result["expected_comparison"] = comparison
            result["ok"] = result["ok"] and all(c["match"] for c in comparison.values())
        if include_plugins:
            result["plugins"] = self.plugin_status()
        if include_schema:
            result["schema"] = self.schema_status()
        return result

    # -------------------------------------------------------------- retrieval
    def vector_search(self, embedding: Sequence[float], top_k: int = 5,
                      strategy: str | None = None) -> list[dict]:
        """Vector-index search. The index has no strategy filter, so we
        over-fetch and filter in Cypher, doubling the fetch until top_k
        strategy matches are found or the whole corpus has been scanned
        (a fixed 4x over-fetch silently returned too few results when the
        requested strategy was a minority of the graph).

        Returned 'score' is the TRUE cosine similarity recomputed in Python
        from the stored embedding; 'index_score' is Neo4j's raw vector-index
        score (normalized to [0,1] for cosine), kept for transparency."""
        validate_embedding(embedding)
        _check_limit(top_k, "top_k", maximum=1000)
        if strategy is not None and strategy not in STRATEGIES:
            raise ValueError(f"unknown strategy {strategy!r}, expected one of {STRATEGIES} or None")
        # Chunk counts change only on ingestion; cache 60s instead of two
        # full count scans on every question (speed, 2026-12-19).
        import time as _time
        cached = self._count_cache.get(strategy)
        if cached and _time.time() - cached[2] < 60:
            total, matching = cached[0], cached[1]
        else:
            counts = self.run(
                "CALL { MATCH (c:Chunk) RETURN count(c) AS total } "
                "CALL { MATCH (c:Chunk) WHERE $strategy IS NULL OR c.strategy = $strategy "
                "RETURN count(c) AS matching } RETURN total, matching",
                strategy=strategy)
            total = int(counts[0]["total"]) if counts else 0
            matching = int(counts[0]["matching"]) if counts else 0
            self._count_cache[strategy] = (total, matching, _time.time())
        if total == 0 or matching == 0:
            return []
        q = ("CALL db.index.vector.queryNodes('chunk_embedding', $fetch, $embedding) "
             "YIELD node, score "
             "WHERE $strategy IS NULL OR node.strategy = $strategy "
             "MATCH (a:Article)-[:HAS_CHUNK]->(node) "
             "WITH node, score, min(a.article_id) AS article_id "
             "RETURN node.chunk_id AS chunk_id, node.text AS text, "
             "node.strategy AS strategy, node.embedding AS embedding, "
             "article_id, score AS index_score "
             "ORDER BY index_score DESC, chunk_id ASC LIMIT $top_k")
        fetch = min(total, MAX_VECTOR_FETCH, max(top_k * 4, top_k))
        rows: list[dict] = []
        while True:
            rows = self.run(q, fetch=fetch,
                            embedding=[float(x) for x in embedding],
                            strategy=strategy, top_k=top_k)
            if len(rows) >= top_k or fetch >= min(total, MAX_VECTOR_FETCH):
                break
            fetch = min(total, MAX_VECTOR_FETCH, fetch * 2)
        out = []
        for r in rows:
            stored = r.pop("embedding", None)
            r["score"] = (round(cosine_similarity(embedding, stored), 6)
                          if stored else 0.0)
            out.append(r)
        return out

    def expand_via_entities(self, chunk_ids: Sequence[str], limit: int = 20,
                            strategy: str | None = None,
                            max_entity_degree: int = 300) -> list[dict]:
        """Depth<=2 expansion: Chunk -MENTIONS-> Entity <-MENTIONS- Chunk.

        strategy: when set, expanded chunks are restricted to that strategy
        (required for a fair semantic+GraphRAG evaluation config; without it
        expansion silently mixes fixed/sentence chunks into a semantic run).
        max_entity_degree: hub guard — entities mentioned by more chunks than
        this (e.g. 'patients') are not traversed, bounding fan-out cost."""
        _check_limit(limit)
        if strategy is not None and strategy not in STRATEGIES:
            raise ValueError(f"unknown strategy {strategy!r}")
        if not chunk_ids:
            return []
        q = ("MATCH (seed:Chunk)-[:MENTIONS]->(e:Entity) "
             "WHERE seed.chunk_id IN $chunk_ids "
             "WITH DISTINCT e "
             "OPTIONAL MATCH (any:Chunk)-[:MENTIONS]->(e) "
             "WITH e, count(DISTINCT any) AS degree WHERE degree <= $max_degree "
             "MATCH (e)<-[:MENTIONS]-(other:Chunk) "
             "WHERE NOT other.chunk_id IN $chunk_ids "
             "AND ($strategy IS NULL OR other.strategy = $strategy) "
             "MATCH (a:Article)-[:HAS_CHUNK]->(other) "
             "WITH other, min(a.article_id) AS article_id, "
             "count(DISTINCT e) AS shared, "
             "collect(DISTINCT e.name)[..5] AS shared_entity_names "
             "RETURN other.chunk_id AS chunk_id, other.text AS text, "
             "other.strategy AS strategy, other.embedding AS embedding, "
             "article_id, shared, shared_entity_names "
             "ORDER BY shared DESC, chunk_id ASC LIMIT $limit")
        return self.run(q, chunk_ids=list(chunk_ids), limit=limit,
                        strategy=strategy, max_degree=max_entity_degree)

    def expand_via_similar(self, chunk_ids: Sequence[str], limit: int = 20,
                           strategy: str | None = None) -> list[dict]:
        """Neighbours over SEMANTIC_SIMILAR edges (treated as undirected).
        Returns no rows until similar edges have actually been created."""
        _check_limit(limit)
        if strategy is not None and strategy not in STRATEGIES:
            raise ValueError(f"unknown strategy {strategy!r}")
        if not chunk_ids:
            return []
        q = ("MATCH (seed:Chunk)-[r:SEMANTIC_SIMILAR]-(other:Chunk) "
             "WHERE seed.chunk_id IN $chunk_ids "
             "AND NOT other.chunk_id IN $chunk_ids "
             "AND ($strategy IS NULL OR other.strategy = $strategy) "
             "MATCH (a:Article)-[:HAS_CHUNK]->(other) "
             "WITH other, min(a.article_id) AS article_id, max(r.score) AS similarity "
             "RETURN other.chunk_id AS chunk_id, other.text AS text, "
             "other.strategy AS strategy, other.embedding AS embedding, "
             "article_id, similarity "
             "ORDER BY similarity DESC, chunk_id ASC LIMIT $limit")
        return self.run(q, chunk_ids=list(chunk_ids), limit=limit, strategy=strategy)

    # ------------------------------------------------------------ subgraphs
    @staticmethod
    def _rows_to_subgraph(rows: list[dict],
                          similar_edges: Sequence[dict] = ()) -> dict:
        nodes, edges, seen_nodes, seen_edges = [], [], set(), set()

        def add_node(nid, label, kind):
            if nid not in seen_nodes:
                seen_nodes.add(nid)
                nodes.append({"id": nid, "label": label, "kind": kind})

        def add_edge(source, target, rel_type):
            key = (source, target, rel_type)
            if key not in seen_edges:
                seen_edges.add(key)
                edges.append({"source": source, "target": target, "type": rel_type})

        for r in rows:
            add_node(r["article_id"], r.get("title") or "Paper", "Article")
            add_node(r["chunk_id"], (r.get("chunk_text") or "Chunk")[:42], "Chunk")
            add_node("entity:" + r["entity"], r["entity"], "Entity")
            add_edge(r["article_id"], r["chunk_id"], "HAS_CHUNK")
            add_edge(r["chunk_id"], "entity:" + r["entity"], "MENTIONS")
        for e in similar_edges:
            if e["source"] in seen_nodes and e["target"] in seen_nodes:
                add_edge(e["source"], e["target"], "SEMANTIC_SIMILAR")
        return {"nodes": nodes, "edges": edges}

    def subgraph(self, chunk_ids: Sequence[str], limit: int = 100) -> dict:
        """Bounded Article-Chunk-Entity subgraph for the given chunks, plus
        any SEMANTIC_SIMILAR edges among them. Nodes/edges de-duplicated."""
        _check_limit(limit)
        if not chunk_ids:
            return {"nodes": [], "edges": []}
        rows = self.run(
            "MATCH (a:Article)-[:HAS_CHUNK]->(c:Chunk)-[:MENTIONS]->(e:Entity) "
            "WHERE c.chunk_id IN $chunk_ids "
            "RETURN a.article_id AS article_id, a.title AS title, "
            "c.chunk_id AS chunk_id, c.text AS chunk_text, "
            "e.name AS entity, e.type AS entity_type "
            "ORDER BY c.chunk_id, e.name LIMIT $limit",
            chunk_ids=list(chunk_ids), limit=limit)
        similar = self.run(
            "MATCH (a:Chunk)-[r:SEMANTIC_SIMILAR]->(b:Chunk) "
            "WHERE a.chunk_id IN $chunk_ids AND b.chunk_id IN $chunk_ids "
            "RETURN a.chunk_id AS source, b.chunk_id AS target, r.score AS score "
            "LIMIT $limit", chunk_ids=list(chunk_ids), limit=limit)
        return self._rows_to_subgraph(rows, similar)

    def sample_subgraph(self, limit: int = 60) -> dict:
        """A small real slice of the graph around the most-mentioned entities,
        so the Knowledge Graph page is not blank after ingestion. Entity
        degree is counted across the whole graph first (grouping the matched
        Article-Chunk-Entity rows would give every row weight 1)."""
        _check_limit(limit)
        entity_limit = max(5, min(12, limit // 4 or 5))
        top = self.run(
            "MATCH (c:Chunk)-[:MENTIONS]->(e:Entity) "
            "WITH e, count(DISTINCT c) AS mentions "
            "ORDER BY mentions DESC, e.name ASC LIMIT $entity_limit "
            "RETURN e.name AS name, mentions", entity_limit=entity_limit)
        if not top:
            return {"nodes": [], "edges": []}
        rows = self.run(
            "MATCH (a:Article)-[:HAS_CHUNK]->(c:Chunk)-[:MENTIONS]->(e:Entity) "
            "WHERE e.name IN $names "
            "RETURN a.article_id AS article_id, a.title AS title, "
            "c.chunk_id AS chunk_id, c.text AS chunk_text, "
            "e.name AS entity, e.type AS entity_type "
            "ORDER BY e.name, c.chunk_id LIMIT $limit",
            names=[r["name"] for r in top], limit=limit)
        return self._rows_to_subgraph(rows)

    def entity_subgraph(self, name: str, limit: int = 100) -> dict:
        """Bounded neighbourhood of one entity (by normalized name):
        Article-Chunk-Entity rows for chunks mentioning it."""
        _check_limit(limit)
        normalized = normalize_entity_name(name)
        if not normalized:
            return {"nodes": [], "edges": []}
        rows = self.run(
            "MATCH (a:Article)-[:HAS_CHUNK]->(c:Chunk)-[:MENTIONS]->(e:Entity) "
            "WHERE e.name = $name "
            "RETURN a.article_id AS article_id, a.title AS title, "
            "c.chunk_id AS chunk_id, c.text AS chunk_text, "
            "e.name AS entity, e.type AS entity_type "
            "ORDER BY c.chunk_id LIMIT $limit",
            name=normalized, limit=limit)
        return self._rows_to_subgraph(rows)

    def article_entities(self, article_id: str, limit: int = 100) -> list[dict]:
        """Entities mentioned by one article's chunks, most-mentioned first."""
        _check_limit(limit)
        article_id = str(article_id or "").strip()
        if not article_id:
            return []
        return self.run(
            "MATCH (a:Article {article_id: $article_id})-[:HAS_CHUNK]->"
            "(c:Chunk)-[:MENTIONS]->(e:Entity) "
            "RETURN e.name AS name, coalesce(e.display_name, e.name) AS display_name, "
            "e.type AS type, count(DISTINCT c) AS mentions "
            "ORDER BY mentions DESC, name ASC LIMIT $limit",
            article_id=article_id, limit=limit)

    def search_entities(self, term: str, limit: int = 25) -> list[dict]:
        _check_limit(limit)
        term = " ".join(str(term or "").split())
        if not term:
            return []
        return self.run(
            "MATCH (e:Entity) WHERE toLower(e.name) CONTAINS toLower($term) "
            "OPTIONAL MATCH (c:Chunk)-[:MENTIONS]->(e) "
            "RETURN e.name AS name, e.type AS type, count(DISTINCT c) AS mentions "
            "ORDER BY mentions DESC, name ASC LIMIT $limit",
            term=term, limit=limit)




