"""Audit tests: graph / retrieval / LLM / evaluation / optimisation.

All Neo4j/LLM interaction is via fakes/mocks (isolated tests only); live
behaviour is verified on peher's machine with the commands in the audit
report. Metric expectations are hand-calculated.
"""
import json, math, sys, urllib.error
import pytest

from graphrag.config import Settings
from graphrag.evaluation import (CONFIGS, aggregate, bertscore_f1, evaluate,
                                 manual_comparison, match_questions,
                                 recall_at_k, reciprocal_rank, rouge_l,
                                 write_evaluation_outputs)
from graphrag.graph import (GraphStore, find_similar_pairs, integrity_report,
                            INTEGRITY_QUERIES)
from graphrag.llm import LLMClient, LLMUnavailable, _model_present
from graphrag.optimization import (decompose_query_with_status, gds_rerank,
                                   gds_rerank_with_status, is_complex,
                                   parse_subquestions, retrieve_decomposed)
from graphrag.rag_pipeline import (RAGPipeline, RetrievedChunk,
                                   deduplicate_and_rerank, pubmed_url)


def vec(*pairs):
    v = [0.0] * 384
    for i, x in pairs:
        v[i] = x
    return v


# --------------------------------------------------------------------- graph
class FakeIngestGraph(GraphStore):
    """Simulates MERGE semantics in memory to test idempotency logic."""
    def __init__(self):
        super().__init__(Settings(neo4j_password="x"))
        self.articles, self.chunks, self.entities = {}, {}, {}
        self.has_chunk, self.mentions, self.similar = set(), set(), {}

    def run(self, query, **params):
        rows = params.get("rows", [])
        if "MERGE (a:Article" in query and "MERGE (c:Chunk" not in query:
            for r in rows:
                cur = self.articles.setdefault(r["article_id"],
                                               {"title": None, "pub_date": None})
                cur["title"] = r["title"] or cur["title"]
                cur["pub_date"] = r["pub_date"] or cur["pub_date"]
        elif "MERGE (c:Chunk" in query:
            for r in rows:
                self.articles.setdefault(r["article_id"],
                                         {"title": None, "pub_date": None})
                self.chunks[r["chunk_id"]] = r
                self.has_chunk.add((r["article_id"], r["chunk_id"]))
        elif "MERGE (e:Entity" in query:
            for r in rows:
                cur = self.entities.get(r["name"])
                if cur is None or cur == "ENTITY":
                    self.entities[r["name"]] = r["type"]
                self.mentions.add((r["chunk_id"], r["name"]))
        elif "SEMANTIC_SIMILAR" in query and "MERGE" in query:
            for r in rows:
                self.similar[(r["a"], r["b"])] = r["score"]
        else:
            raise AssertionError(f"unexpected query: {query[:80]}")
        return []


def test_ingestion_idempotent_and_strategy_separated():
    g = FakeIngestGraph()
    articles = [{"article_id": "sp_1", "title": None, "pub_date": None},
                {"article_id": "sp_1", "title": "Real Title", "pub_date": None}]
    assert g.ingest_articles(articles) == 1  # duplicates de-duplicated
    assert g.articles["sp_1"]["title"] == "Real Title"
    chunks = [
        {"article_id": "sp_1", "chunk_id": "sp_1::fixed::0",
         "text": "metformin diabetes", "strategy": "fixed"},
        {"article_id": "sp_1", "chunk_id": "sp_1::semantic::0",
         "text": "metformin diabetes", "strategy": "semantic"},
        {"article_id": "sp_1", "chunk_id": "sp_1::semantic::1",
         "text": "no entities here", "strategy": "semantic"},
    ]
    embs = [vec((0, 1.0)), vec((0, 1.0)), vec((1, 1.0))]
    ents = [[{"name": " Diabetes ", "type": "disease"},
             {"name": "diabetes", "type": "ENTITY"}],
            [{"name": "DIABETES", "type": "ENTITY"}], []]
    for _ in range(2):  # re-ingest must not inflate anything
        assert g.ingest_chunks(chunks, embs, ents) == 3
        assert g.ingest_articles(articles) == 1
    assert len(g.chunks) == 3 and len(g.has_chunk) == 3
    assert g.entities == {"diabetes": "DISEASE"}  # normalized, type not flipped
    assert len(g.mentions) == 2
    assert "sp_1::semantic::1" in g.chunks  # zero-entity chunk still ingested


def test_ingestion_guards():
    g = FakeIngestGraph()
    base = {"article_id": "a", "chunk_id": "a::fixed::0", "text": "t",
            "strategy": "fixed"}
    with pytest.raises(ValueError, match="conflicting duplicate"):
        g.ingest_chunks([base, {**base, "strategy": "sentence"}],
                        [vec((0, 1.0))] * 2)
    with pytest.raises(ValueError, match="unknown strategy"):
        g.ingest_chunks([{**base, "strategy": "bogus"}], [vec((0, 1.0))])
    with pytest.raises(ValueError, match="empty text"):
        g.ingest_chunks([{**base, "text": "  "}], [vec((0, 1.0))])
    with pytest.raises(ValueError, match="article_id"):
        g.ingest_articles([{"article_id": ""}])


def test_find_similar_pairs_hand_calculated():
    chunks = [{"chunk_id": "b::semantic::0", "strategy": "semantic"},
              {"chunk_id": "a::semantic::0", "strategy": "semantic"},
              {"chunk_id": "c::semantic::0", "strategy": "semantic"},
              {"chunk_id": "d::fixed::0", "strategy": "fixed"},
              {"chunk_id": "e::semantic::0", "strategy": "semantic"}]
    embs = [vec((0, 1.0)), vec((0, 1.0)), vec((1, 1.0)), vec((0, 1.0)),
            vec((0, 0.85), (1, math.sqrt(1 - 0.85 ** 2)))]  # cosine exactly .85
    pairs = find_similar_pairs(chunks, embs, threshold=0.85)
    # only a-b (cosine 1.0); c orthogonal, d wrong strategy, e not > 0.85
    assert pairs == [{"a": "a::semantic::0", "b": "b::semantic::0", "score": 1.0}]
    with pytest.raises(ValueError, match="max_chunks"):
        find_similar_pairs(chunks, embs, max_chunks=2)
    with pytest.raises(ValueError, match="duplicate chunk_id"):
        find_similar_pairs(chunks + [chunks[0]], embs + [embs[0]])


class FakeStatsGraph(GraphStore):
    def __init__(self, integrity_counts=None):
        super().__init__(Settings(neo4j_password="x"))
        self.integrity_counts = integrity_counts or {}
        self._by_query = {q: name for name, (q, _s) in INTEGRITY_QUERIES.items()}

    def run(self, query, **params):
        if "CALL { MATCH (a:Article)" in query:
            return [{"articles": 6000, "chunks": 28285, "entities": 87243,
                     "unique_entities": 87243, "relationships": 603251}]
        if "c.strategy AS strategy" in query:
            return [{"strategy": "fixed", "n": 13631},
                    {"strategy": "sentence", "n": 14654}]
        if "type(r) AS rel_type" in query:
            return [{"rel_type": "HAS_CHUNK", "n": 28285},
                    {"rel_type": "MENTIONS", "n": 574966}]
        if query in self._by_query:
            return [{"n": self.integrity_counts.get(self._by_query[query], 0)}]
        raise AssertionError(query[:80])


def test_stats_and_validate_graph():
    g = FakeStatsGraph({"articles_missing_title_or_pub_date": 6000})
    stats = g.stats()
    assert stats["chunks_by_strategy"] == {"fixed": 13631, "sentence": 14654,
                                           "semantic": 0}
    assert stats["relationships_by_type"]["SEMANTIC_SIMILAR"] == 0
    assert stats["unique_entities"] == 87243
    report = g.validate_graph(expected={"articles": 6000, "chunks": 28285},
                              include_plugins=False, include_schema=False)
    assert report["ok"] and report["ready"]
    assert report["warnings"] == ["articles_missing_title_or_pub_date"]
    bad = FakeStatsGraph({"orphan_chunks_no_article": 3}).validate_graph(
        include_plugins=False, include_schema=False)
    assert not bad["ok"] and bad["violations"] == ["orphan_chunks_no_article"]
    assert integrity_report({})["ok"]


def test_plugin_status_distinguishes_failure():
    class Down(GraphStore):
        def run(self, query, **params):
            raise ConnectionError("refused")
    status = Down(Settings(neo4j_password="x")).plugin_status()
    assert status["apoc"] is False and "refused" in status["errors"]["apoc"]


class FakeVectorGraph(GraphStore):
    """Corpus where semantic chunks are rare in the global ranking."""
    def __init__(self):
        super().__init__(Settings(neo4j_password="x"))
        self.corpus = []
        for i in range(100):  # global order: 9 fixed, 1 semantic, repeat
            strategy = "semantic" if i % 10 == 9 else "fixed"
            self.corpus.append({"chunk_id": f"c{i}::{strategy}::0",
                                "article_id": f"a{i}", "text": "t",
                                "strategy": strategy,
                                "embedding": vec((0, 0.6), (1, 0.8)),
                                "index_score": 1.0 - i / 1000})
        self.fetches = []

    def run(self, query, **params):
        if "RETURN total, matching" in query:
            matching = sum(1 for c in self.corpus
                           if params["strategy"] is None
                           or c["strategy"] == params["strategy"])
            return [{"total": len(self.corpus), "matching": matching}]
        self.fetches.append(params["fetch"])
        rows = [dict(c) for c in self.corpus[:params["fetch"]]
                if params["strategy"] is None
                or c["strategy"] == params["strategy"]]
        return rows[:params["top_k"]]


def test_vector_search_deepens_fetch_and_true_cosine():
    g = FakeVectorGraph()
    rows = g.vector_search(vec((0, 1.0)), top_k=5, strategy="semantic")
    assert len(rows) == 5                      # fixed 4x fetch would give 2
    assert g.fetches == [20, 40, 80]           # doubling until satisfied
    assert all(r["strategy"] == "semantic" for r in rows)
    assert rows[0]["score"] == pytest.approx(0.6)   # true cosine, not index score
    assert rows[0]["index_score"] > 0.99
    assert g.vector_search(vec((0, 1.0)), top_k=5, strategy="sentence") == []
    with pytest.raises(ValueError):
        g.vector_search(vec((0, 1.0)), strategy="bogus")


def test_subgraph_dedupes_edges_and_search_guard():
    class FakeSub(GraphStore):
        def run(self, query, **params):
            if "SEMANTIC_SIMILAR" in query:
                return [{"source": "c1", "target": "c2", "score": 0.9}]
            row = {"article_id": "a1", "title": None, "chunk_id": "c1",
                   "entity": "diabetes", "entity_type": "DISEASE"}
            return [row, dict(row),
                    {**row, "chunk_id": "c2", "entity": "metformin"}]
    g = FakeSub(Settings(neo4j_password="x"))
    sub = g.subgraph(["c1", "c2"])
    assert len(sub["nodes"]) == 5  # a1, c1, c2, 2 entities
    assert len(sub["edges"]) == 5  # 2 HAS_CHUNK + 2 MENTIONS + 1 SIMILAR
    assert g.search_entities("   ") == []
    assert g.subgraph([]) == {"nodes": [], "edges": []}


# ----------------------------------------------------------------- retrieval
class FakeRetrievalGraph:
    def __init__(self):
        self.expand_calls = []
        self.hits = [{"chunk_id": f"c{i}", "article_id": f"a{i}",
                      "text": f"evidence {i}", "strategy": "semantic",
                      "score": 0.9 - i * 0.05} for i in range(10)]

    def vector_search(self, emb, top_k=5, strategy=None):
        return [dict(h, strategy=strategy or h["strategy"])
                for h in self.hits[:top_k]]

    def expand_via_entities(self, ids, limit=20, strategy=None):
        self.expand_calls.append((list(ids), strategy))
        return [{"chunk_id": "g1", "article_id": "ag", "text": "graph evidence",
                 "strategy": strategy or "semantic", "shared": 4,
                 "embedding": vec((0, 0.72), (1, math.sqrt(1 - 0.72 ** 2))),
                 "shared_entity_names": ["diabetes"]}]


class FakeLLM:
    def __init__(self, answer="Metformin helps [c0]."):
        self.answer, self.calls = answer, []
    def complete(self, system, user):
        self.calls.append((system, user))
        return self.answer


def test_retrieve_traditional_vs_graph_and_top_k(embedder):
    graph = FakeRetrievalGraph()
    class E0Embedder:
        def encode(self, texts):
            return [vec((0, 1.0)) for _ in texts]
    pipe = RAGPipeline(embedder=E0Embedder(), graph=graph, llm=FakeLLM())
    trad = pipe.retrieve("does metformin work?", top_k=5, expand_graph=False)
    graphrag = pipe.retrieve("does metformin work?", top_k=5, expand_graph=True,
                             strategy="semantic")
    assert [c.chunk_id for c in trad] == ["c0", "c1", "c2", "c3", "c4"]
    assert "g1" in {c.chunk_id for c in graphrag}
    assert graph.expand_calls[-1][1] == "semantic"  # expansion strategy-filtered
    assert len(pipe.retrieve("q?", top_k=3, expand_graph=False)) == 3
    assert len(pipe.retrieve("q?", top_k=8, expand_graph=False)) == 8
    g1 = next(c for c in graphrag if c.chunk_id == "g1")
    # True cosine from stored embedding (0.72) + shared-entity bonus 0.10,
    # so the graph chunk genuinely competes with vector hits.
    assert g1.score == pytest.approx(0.72) and g1.source == "graph_expansion"
    assert g1.combined_score == pytest.approx(0.82)
    with pytest.raises(ValueError):
        pipe.retrieve("q?", strategy="bogus")
    with pytest.raises(ValueError):
        pipe.retrieve("   ")
    with pytest.raises(ValueError):
        pipe.retrieve("x" * 2001)


def test_dedup_merges_vector_and_graph_evidence_without_mutation():
    vector = RetrievedChunk("c1", "a1", "t", score=0.8, source="vector")
    graph = RetrievedChunk("c1", "a1", "t", score=0.0, graph_distance=2,
                           shared_entities=2, source="graph_expansion",
                           shared_entity_names=["diabetes"])
    ranked = deduplicate_and_rerank([vector, graph], top_k=5)
    assert len(ranked) == 1
    assert ranked[0].source == "both"
    assert ranked[0].combined_score == pytest.approx(0.8 + 0.05)
    assert vector.combined_score == 0.0  # input untouched


def test_generate_insufficient_evidence_and_citations(embedder):
    llm = FakeLLM()
    pipe = RAGPipeline(embedder=embedder, graph=FakeRetrievalGraph(), llm=llm)
    nothing = [RetrievedChunk("c9", "a9", "irrelevant", score=0.01,
                              combined_score=0.01)]
    result = pipe.generate("q?", nothing)
    assert result["insufficient_evidence"] and not result["grounded"]
    assert llm.calls == []  # LLM not called when retrieval found nothing
    # Modest-but-real evidence (old 0.10 cut-off refused these): answer with
    # a weak-evidence flag instead of refusing (2026-12-19).
    modest = [RetrievedChunk("c8", "a8", "some evidence", score=0.05,
                             combined_score=0.05)]
    modest_result = pipe.generate("q?", modest)
    assert not modest_result["insufficient_evidence"]
    assert modest_result["weak_evidence"] is True
    assert llm.calls  # LLM was called
    strong = [RetrievedChunk("c0", "sp_hash", "evidence", score=0.9,
                             combined_score=0.9)]
    ok = pipe.generate("q?", strong)
    assert ok["grounded"] and ok["citations"] == ["c0"]
    assert ok["sources"][0]["pubmed_url"] is None  # hash id is not a PMID
    assert pubmed_url("12345", {"12345"}) == \
        "https://pubmed.ncbi.nlm.nih.gov/12345/"
    assert pubmed_url("12345") is None  # unverified numeric id: no link
    pipe.llm = FakeLLM("Claim [invented_id].")
    bad = pipe.generate("q?", strong)
    assert not bad["grounded"] and bad["invalid_citations"] == ["invented_id"]
    system, user = pipe.build_prompt("q?", strong)
    assert "long answer" not in user and "[1] evidence" in user


def test_answer_toggles_and_latency(embedder):
    class BrokenGDS(FakeRetrievalGraph):
        def run(self, *a, **k):
            raise RuntimeError("gds missing")
    pipe = RAGPipeline(embedder=embedder, graph=BrokenGDS(), llm=FakeLLM())
    result = pipe.answer("does metformin work?", top_k=5, expand_graph=True,
                         rerank_algorithm="pagerank")
    assert result["rerank_status"]["applied"] is False
    assert "GDS unavailable" in result["rerank_status"]["reason"]
    assert result["retrieval_latency_s"] >= 0
    assert result["generation_latency_s"] >= 0
    assert result["total_latency_s"] >= result["retrieval_latency_s"]


# ----------------------------------------------------------------------- LLM
def test_ollama_model_present_exact_tag():
    assert _model_present("llama3.2:3b-fast", ["llama3.2:3b-fast"])
    assert not _model_present("llama3.2", ["llama3.2:3b-fast"])
    assert _model_present("llama3.1", ["llama3.1:latest"])


def test_llm_status_ready_vs_configured(monkeypatch):
    import graphrag.llm as llm_mod
    settings = Settings(llm_provider="ollama", ollama_model="llama3.2:3b-fast",
                        ollama_base_url="http://localhost:11434")
    def fake_urlopen(req, timeout=None):
        raise urllib.error.URLError("connection refused")
    monkeypatch.setattr(llm_mod.urllib.request, "urlopen", fake_urlopen)
    status = LLMClient(settings).status()
    assert status["settings_present"] is True
    assert status["configured"] is False  # legacy alias of ready-when-probed
    assert status["reachable"] is False and status["ready"] is False
    unknown = LLMClient(Settings(llm_provider="bogus")).status()
    assert unknown["ready"] is False and "Unknown" in unknown["guidance"]


def test_llm_complete_failures(monkeypatch):
    import graphrag.llm as llm_mod
    settings = Settings(llm_provider="ollama", ollama_model="m1",
                        ollama_base_url="http://localhost:11434")
    def http_404(req, timeout=None):
        raise urllib.error.HTTPError(req.full_url, 404, "not found", None,
                                     __import__("io").BytesIO(
                                         b'{"error":"model not found"}'))
    monkeypatch.setattr(llm_mod.urllib.request, "urlopen", http_404)
    with pytest.raises(LLMUnavailable, match="ollama pull m1"):
        LLMClient(settings).complete("sys", "user")
    with pytest.raises(ValueError):
        LLMClient(settings).complete("", "user")


# ---------------------------------------------------------------- evaluation
def test_metrics_hand_calculated_with_duplicates():
    retrieved = ["c9", "c9", "c1", "c2", "c3", "c4", "c5"]
    gold = {"c1", "c5", "c7"}
    # deduped ranking: c9 c1 c2 c3 c4 | c5 -> recall@5 = 1/3, @10 = 2/3
    assert recall_at_k(retrieved, gold, 5) == pytest.approx(1 / 3)
    assert recall_at_k(retrieved, gold, 10) == pytest.approx(2 / 3)
    assert reciprocal_rank(retrieved, gold) == pytest.approx(1 / 2)
    assert reciprocal_rank(["x", "y"], gold) == 0.0
    with pytest.raises(ValueError):
        recall_at_k(retrieved, gold, 0)
    # ROUGE-L: LCS(a b c d, a c d)=3, P=3/4, R=1, F1=2*.75/1.75=0.857142
    assert rouge_l("a b c d", "a c d") == pytest.approx(6 / 7, abs=0.02)
    assert rouge_l("", "anything") == 0.0


def test_bertscore_unavailable_is_none_not_faked(monkeypatch):
    monkeypatch.setitem(sys.modules, "bert_score", None)
    assert bertscore_f1(["a"], ["a"]) is None
    with pytest.raises(ValueError):
        bertscore_f1(["a"], ["a", "b"])


ABSTRACT = ("Metformin improves glycemic control in adults with type two "
            "diabetes mellitus over twelve weeks of treatment. Patients "
            "receiving metformin showed significantly lower hemoglobin a1c "
            "levels compared with placebo controls in this randomized trial.")
def test_match_questions_honest_text_match():
    articles = [{"article_id": "sp_1", "abstract": ABSTRACT},
                {"article_id": "sp_2", "abstract": ABSTRACT},  # ambiguous twin
                {"article_id": "12345", "abstract": "unrelated text " * 20}]
    qa = [{"pubid": "999", "question": "q?", "context": ABSTRACT,
           "long_answer": "a"},
          {"pubid": "12345", "question": "q2?", "context": "",
           "long_answer": "b"},
          {"pubid": "12345", "question": "dup", "context": "",
           "long_answer": "b"},
          {"pubid": "888", "question": "q3?", "context": "short",
           "long_answer": "c"}]
    matched, report = match_questions(articles, qa)
    # ABSTRACT matches sp_1 AND sp_2 equally -> ambiguous, left unmatched.
    assert [m["pubid"] for m in matched] == ["12345"]
    assert matched[0]["match_method"] == "pmid"
    assert report["ambiguous"] == 1 and report["duplicates_skipped"] == 1
    assert report["matched"] == 1 and report["qa_scanned"] == 4
    matched2, report2 = match_questions(articles[:1], qa[:1], limit=200)
    assert matched2[0]["gold_article_id"] == "sp_1"
    assert matched2[0]["match_method"] == "context_text"
    assert matched2[0]["match_score"] == pytest.approx(1.0)
    assert report2["target_limit"] == 200 and report2["matched"] == 1


class FakeEvalPipeline:
    def __init__(self, fail_once_for=None):
        self.retrieve_calls = self.generate_calls = 0
        self.fail_once_for = fail_once_for
        self._failed = False

    def retrieve(self, question, top_k=10, expand_graph=True, strategy=None):
        self.retrieve_calls += 1
        if self.fail_once_for == (strategy, expand_graph) and not self._failed:
            self._failed = True
            raise RuntimeError("neo4j hiccup")
        ids = [f"gold::{strategy}::0"] + \
              [f"other{i}::{strategy}::0" for i in range(top_k - 1)]
        return [RetrievedChunk(cid, "gold", "evidence", strategy, 0.9)
                for cid in ids]

    def generate(self, question, chunks):
        self.generate_calls += 1
        return {"answer": f"answer [{chunks[0].chunk_id}]", "grounded": True}

    def answer(self, question, top_k=5, expand_graph=True, strategy=None):
        self.retrieve_calls += 1
        chunks = self.retrieve(question, top_k, expand_graph, strategy)
        return {"answer": f"ans [{chunks[0].chunk_id}]",
                "sources": [{"chunk_id": c.chunk_id} for c in chunks],
                "grounded": True, "retrieval_latency_s": 0.01,
                "generation_latency_s": 0.02}


QUESTIONS = [{"pubid": "1", "question": "does it work?", "long_answer": "answer",
              "gold_article_id": "gold", "match_method": "context_text",
              "match_score": 0.95}]
GOLD = {"gold": {s: {f"gold::{s}::0", f"gold::{s}::1"}
                 for s in ("fixed", "sentence", "semantic")}}


def test_evaluate_resumable_and_not_evaluated(tmp_path):
    path = tmp_path / "per_question.jsonl"
    pipe = FakeEvalPipeline()
    result = evaluate(pipe, QUESTIONS, GOLD, path)
    assert pipe.retrieve_calls == 4 and pipe.generate_calls == 4
    agg = result["aggregate"]
    assert set(agg) == {c["name"] for c in CONFIGS}
    for entry in agg.values():
        assert entry["status"] == "evaluated" and entry["n_evaluated"] == 1
        assert entry["recall@5"] == pytest.approx(0.5)  # 1 of 2 gold in top 5
        assert entry["mrr"] == pytest.approx(1.0)
        assert entry["avg_gold_chunks"] == 2
    # Resume: nothing re-asked.
    result2 = evaluate(pipe, QUESTIONS, GOLD, path)
    assert pipe.retrieve_calls == 4 and result2["metadata"]["resumed_rows"] == 4
    # Semantic gold missing -> C/D Not evaluated (None, never zero).
    gold_no_semantic = {"gold": {"fixed": GOLD["gold"]["fixed"],
                                 "sentence": GOLD["gold"]["sentence"]}}
    result3 = evaluate(FakeEvalPipeline(), QUESTIONS, gold_no_semantic,
                       tmp_path / "other.jsonl")
    for name in ("semantic_vector", "semantic_graph"):
        entry = result3["aggregate"][name]
        assert entry["status"] == "not_evaluated"
        assert entry["recall@5"] is None and entry["n_not_evaluated"] == 1
    paths = write_evaluation_outputs(result, tmp_path / "out")
    assert paths["per_question_csv"].exists()
    assert "recall@5" in paths["per_question_csv"].read_text()
    assert json.loads(paths["aggregate_json"].read_text())["fixed_vector"]


def test_evaluate_failure_recorded_and_retried(tmp_path):
    path = tmp_path / "per_question.jsonl"
    path.write_text('{"corrupt line\n')  # crash-truncated checkpoint line
    pipe = FakeEvalPipeline(fail_once_for=("fixed", False))
    result = evaluate(pipe, QUESTIONS, GOLD, path)
    assert result["metadata"]["corrupt_checkpoint_lines"] == 1
    assert result["aggregate"]["fixed_vector"]["n_failed"] == 1
    assert result["aggregate"]["fixed_vector"]["recall@5"] is None
    rows = [json.loads(l) for l in path.read_text().splitlines()]
    failed = [r for r in rows if r["status"] == "failed"]
    assert failed and "neo4j hiccup" in failed[0]["error"]
    result2 = evaluate(pipe, QUESTIONS, GOLD, path)  # retry succeeds
    assert result2["aggregate"]["fixed_vector"]["status"] == "evaluated"
    assert result2["metadata"]["retried_rows"] == 1


def test_aggregate_empty_is_not_evaluated():
    agg = aggregate([], configs=CONFIGS)
    assert set(agg) == {c["name"] for c in CONFIGS}
    assert all(v["status"] == "not_evaluated" and v["mrr"] is None
               for v in agg.values())


def test_manual_comparison_resumable(tmp_path):
    pipe = FakeEvalPipeline()
    checkpoint = tmp_path / "manual.jsonl"
    rows = manual_comparison(pipe, QUESTIONS, strategy="sentence",
                             checkpoint_path=checkpoint)
    assert rows[0]["status"] == "completed"
    assert rows[0]["with_graph"]["rouge_l"] is not None
    assert rows[0]["strategy"] == "sentence"
    calls = pipe.retrieve_calls
    rows2 = manual_comparison(pipe, QUESTIONS, strategy="sentence",
                              checkpoint_path=checkpoint)
    assert pipe.retrieve_calls == calls  # resumed, not re-asked
    assert rows2[0]["pubid"] == "1"


# -------------------------------------------------------------- optimisation
def test_complexity_and_parsing():
    assert not is_complex("Does metformin and insulin work?")
    assert is_complex("How does metformin compare versus insulin?")
    assert parse_subquestions('["What is X in diabetes?", "What is X in diabetes?"]',
                              "orig") == ["What is X in diabetes?"]
    class DownLLM:
        def complete(self, *a):
            raise LLMUnavailable("ollama down")
    status = decompose_query_with_status(
        "How does metformin compare versus insulin for diabetes outcomes?",
        DownLLM())
    assert status["decomposed"] is False and "ollama down" in status["error"]
    assert len(status["sub_questions"]) == 1


def test_retrieve_decomposed_round_robin_and_strategy_default():
    class Pipe:
        llm = FakeLLM('["Sub question one here?", "Sub question two here?"]')
        def __init__(self):
            self.strategies = []
        def retrieve(self, q, top_k=5, expand_graph=True, strategy=None):
            self.strategies.append(strategy)
            prefix = "a" if "one" in q else "b"
            return [RetrievedChunk(f"{prefix}{i}", "art", "t", score=0.9 - i * 0.1)
                    for i in range(4)]
    pipe = Pipe()
    out = retrieve_decomposed(
        pipe, "How does treatment compare versus control in diabetes patients?",
        top_k=4)
    assert pipe.strategies == [None, None]  # matches pipeline default
    ids = {c.chunk_id for c in out["chunks"]}
    assert any(i.startswith("a") for i in ids)
    assert any(i.startswith("b") for i in ids)  # both sub-questions represented
    assert out["decomposed"] and len(out["sub_questions"]) == 2


def test_gds_rerank_applied_fallback_and_no_mutation():
    chunks = [RetrievedChunk("c1", "a1", "t", combined_score=0.9),
              RetrievedChunk("c2", "a2", "t", combined_score=0.5)]
    class FakeGDS:
        def __init__(self, centrality):
            self.centrality, self.dropped = centrality, False
        def run(self, query, **params):
            if "gds.graph.project" in query:
                return [{"name": params["name"]}]
            if "gds.graph.drop" in query:
                self.dropped = True
                return [{"graphName": params["name"]}]
            return [{"chunk_id": k, "score": v}
                    for k, v in self.centrality.items()]
    graph = FakeGDS({"c1": 0.1, "c2": 1.0})
    ranked, status = gds_rerank_with_status(graph, chunks, alpha=0.5)
    assert status["applied"] and graph.dropped  # projection always dropped
    assert ranked[0].chunk_id == "c2"           # centrality flips the order
    assert ranked[0].centrality_score == 1.0
    assert chunks[0].combined_score == 0.9      # input not mutated
    equal, status2 = gds_rerank_with_status(
        FakeGDS({"c1": 0.5, "c2": 0.5}), chunks)
    assert not status2["applied"] and [c.chunk_id for c in equal] == ["c1", "c2"]
    empty, status3 = gds_rerank_with_status(FakeGDS({}), chunks)
    assert not status3["applied"]
    with pytest.raises(ValueError):
        gds_rerank(FakeGDS({}), chunks, algorithm="bogus")
    with pytest.raises(ValueError):
        gds_rerank(FakeGDS({}), chunks, alpha=2.0)




