"""Neo4j knowledge graph: schema, constraints, vector index, UNWIND ingestion.
All queries parameterized. Driver imported lazily so unit tests need no Neo4j."""
from __future__ import annotations
from typing import Iterable, Sequence
from .config import Settings, SETTINGS
from .embeddings import cosine_similarity, validate_embedding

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

class GraphStore:
    def __init__(self, settings: Settings = SETTINGS, driver=None):
        self.settings = settings
        self._driver = driver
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
            self._driver.close(); self._driver = None
    def run(self, query: str, **params) -> list[dict]:
        with self.driver.session(database=self.settings.neo4j_database) as s:
            return [dict(r) for r in s.run(query, **params)]
    def ping(self) -> dict:
        rows = self.run("RETURN 1 AS ok")
        return {"connected": bool(rows and rows[0]["ok"] == 1),
                "uri": self.settings.neo4j_uri}
    def plugin_status(self) -> dict:
        status = {"apoc": False, "gds": False}
        try:
            self.run("RETURN apoc.version() AS v"); status["apoc"] = True
        except Exception:
            pass
        try:
            self.run("RETURN gds.version() AS v"); status["gds"] = True
        except Exception:
            pass
        return status
    def create_schema(self) -> None:
        for q in CONSTRAINTS + INDEXES + [VECTOR_INDEX]:
            self.run(q)
    def ingest_articles(self, articles: Sequence[dict], batch: int = 500) -> int:
        q = ("UNWIND $rows AS row MERGE (a:Article {article_id: row.article_id}) "
             "SET a.title = row.title, a.pub_date = row.pub_date")
        for i in range(0, len(articles), batch):
            self.run(q, rows=[{"article_id": a["article_id"], "title": a.get("title"),
                               "pub_date": a.get("pub_date")} for a in articles[i:i + batch]])
        return len(articles)
    def ingest_chunks(self, chunks: Sequence[dict], embeddings: Sequence[Sequence[float]],
                      entities_per_chunk: Sequence[Sequence] | None = None,
                      batch: int = 200) -> int:
        """Idempotent: MERGE on chunk_id/entity name, MERGE relationships."""
        if len(chunks) != len(embeddings):
            raise ValueError("chunks/embeddings length mismatch")
        rows = []
        for idx, (c, emb) in enumerate(zip(chunks, embeddings)):
            validate_embedding(emb)
            ents = []
            if entities_per_chunk:
                for e in entities_per_chunk[idx]:
                    ents.append({"name": e.name, "type": e.type} if hasattr(e, "name")
                                else {"name": e["name"], "type": e.get("type", "ENTITY")})
            rows.append({"article_id": c["article_id"], "chunk_id": c["chunk_id"],
                         "text": c["text"], "strategy": c["strategy"],
                         "embedding": [float(x) for x in emb], "entities": ents})
        q = ("UNWIND $rows AS row "
             "MERGE (a:Article {article_id: row.article_id}) "
             "MERGE (c:Chunk {chunk_id: row.chunk_id}) "
             "SET c.text = row.text, c.strategy = row.strategy, c.embedding = row.embedding "
             "MERGE (a)-[:HAS_CHUNK]->(c) "
             "WITH c, row UNWIND row.entities AS ent "
             "MERGE (e:Entity {name: ent.name}) SET e.type = ent.type "
             "MERGE (c)-[:MENTIONS]->(e)")
        for i in range(0, len(rows), batch):
            self.run(q, rows=rows[i:i + batch])
        return len(rows)
    def create_semantic_similar(self, chunks: Sequence[dict],
                                embeddings: Sequence[Sequence[float]],
                                threshold: float = 0.85) -> int:
        """SEMANTIC_SIMILAR edges where cosine > threshold (same strategy only,
        different chunks). Pairwise in Python; chunk count per strategy is modest
        for 5k abstracts. For larger corpora use vector-index kNN instead."""
        pairs = []
        for i in range(len(chunks)):
            for j in range(i + 1, len(chunks)):
                if chunks[i]["strategy"] != chunks[j]["strategy"]:
                    continue
                sim = cosine_similarity(embeddings[i], embeddings[j])
                if sim > threshold:
                    pairs.append({"a": chunks[i]["chunk_id"], "b": chunks[j]["chunk_id"],
                                  "score": sim})
        q = ("UNWIND $rows AS row MATCH (a:Chunk {chunk_id: row.a}), (b:Chunk {chunk_id: row.b}) "
             "MERGE (a)-[r:SEMANTIC_SIMILAR]->(b) SET r.score = row.score")
        for i in range(0, len(pairs), 500):
            self.run(q, rows=pairs[i:i + 500])
        return len(pairs)
    def stats(self) -> dict:
        rows = self.run(
            "MATCH (a:Article) WITH count(a) AS articles "
            "MATCH (c:Chunk) WITH articles, count(c) AS chunks "
            "MATCH (e:Entity) WITH articles, chunks, count(e) AS entities "
            "MATCH ()-[r]->() RETURN articles, chunks, entities, count(r) AS relationships")
        return rows[0] if rows else {"articles": 0, "chunks": 0, "entities": 0, "relationships": 0}
    def vector_search(self, embedding: Sequence[float], top_k: int = 5,
                      strategy: str | None = None) -> list[dict]:
        validate_embedding(embedding)
        # Over-fetch then filter by strategy in Cypher (vector index has no filter)
        q = ("CALL db.index.vector.queryNodes('chunk_embedding', $fetch, $embedding) "
             "YIELD node, score "
             "WHERE $strategy IS NULL OR node.strategy = $strategy "
             "MATCH (a:Article)-[:HAS_CHUNK]->(node) "
             "RETURN node.chunk_id AS chunk_id, node.text AS text, "
             "node.strategy AS strategy, a.article_id AS article_id, score "
             "ORDER BY score DESC LIMIT $top_k")
        return self.run(q, fetch=max(top_k * 4, top_k), embedding=[float(x) for x in embedding],
                        strategy=strategy, top_k=top_k)
    def expand_via_entities(self, chunk_ids: Sequence[str], limit: int = 20) -> list[dict]:
        """Depth<=2: Chunk -> MENTIONS -> Entity <- MENTIONS <- Chunk."""
        q = ("MATCH (seed:Chunk)-[:MENTIONS]->(e:Entity)<-[:MENTIONS]-(other:Chunk) "
             "WHERE seed.chunk_id IN $chunk_ids AND NOT other.chunk_id IN $chunk_ids "
             "MATCH (a:Article)-[:HAS_CHUNK]->(other) "
             "WITH other, a, count(DISTINCT e) AS shared "
             "RETURN other.chunk_id AS chunk_id, other.text AS text, "
             "other.strategy AS strategy, a.article_id AS article_id, shared "
             "ORDER BY shared DESC LIMIT $limit")
        return self.run(q, chunk_ids=list(chunk_ids), limit=limit)
    def subgraph(self, chunk_ids: Sequence[str], limit: int = 100) -> dict:
        rows = self.run(
            "MATCH (a:Article)-[:HAS_CHUNK]->(c:Chunk)-[:MENTIONS]->(e:Entity) "
            "WHERE c.chunk_id IN $chunk_ids "
            "RETURN a.article_id AS article_id, c.chunk_id AS chunk_id, "
            "e.name AS entity, e.type AS entity_type LIMIT $limit",
            chunk_ids=list(chunk_ids), limit=limit)
        nodes, edges, seen = [], [], set()
        def add(nid, label, kind):
            if nid not in seen:
                seen.add(nid); nodes.append({"id": nid, "label": label, "kind": kind})
        for r in rows:
            add(r["article_id"], r["article_id"], "Article")
            add(r["chunk_id"], r["chunk_id"], "Chunk")
            add("entity:" + r["entity"], r["entity"], "Entity")
            edges.append({"source": r["article_id"], "target": r["chunk_id"], "type": "HAS_CHUNK"})
            edges.append({"source": r["chunk_id"], "target": "entity:" + r["entity"], "type": "MENTIONS"})
        return {"nodes": nodes, "edges": edges}
    def sample_subgraph(self, limit: int = 60) -> dict:
        """A small real slice of the graph (most-mentioned entities first),
        so the Knowledge Graph page is not blank after ingestion."""
        rows = self.run(
            "MATCH (a:Article)-[:HAS_CHUNK]->(c:Chunk)-[:MENTIONS]->(e:Entity) "
            "WITH a, c, e, count(*) AS w ORDER BY w DESC LIMIT $limit "
            "RETURN a.article_id AS article_id, c.chunk_id AS chunk_id, "
            "e.name AS entity, e.type AS entity_type", limit=limit)
        nodes, edges, seen = [], [], set()
        def add(nid, label, kind):
            if nid not in seen:
                seen.add(nid); nodes.append({"id": nid, "label": label, "kind": kind})
        for r in rows:
            add(r["article_id"], r["article_id"], "Article")
            add(r["chunk_id"], r["chunk_id"], "Chunk")
            add("entity:" + r["entity"], r["entity"], "Entity")
            edges.append({"source": r["article_id"], "target": r["chunk_id"],
                          "type": "HAS_CHUNK"})
            edges.append({"source": r["chunk_id"], "target": "entity:" + r["entity"],
                          "type": "MENTIONS"})
        return {"nodes": nodes, "edges": edges}
    def search_entities(self, term: str, limit: int = 25) -> list[dict]:
        return self.run(
            "MATCH (e:Entity) WHERE toLower(e.name) CONTAINS toLower($term) "
            "OPTIONAL MATCH (c:Chunk)-[:MENTIONS]->(e) "
            "RETURN e.name AS name, e.type AS type, count(c) AS mentions "
            "ORDER BY mentions DESC LIMIT $limit", term=term, limit=limit)
