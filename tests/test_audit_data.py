"""Audit tests (2026-12-19): corpus size/dedup/validation, chunkers,
entity filtering, embedding dim enforcement. Fakes/mocks only — no network,
no SciSpacy, no MiniLM, no Neo4j."""
import inspect
import json
import math

import pytest

from graphrag import data as data_mod
from graphrag.chunker import (Chunk, chunk_article, chunk_stats,
                              fixed_token_chunks, semantic_chunks,
                              sentence_boundary_chunks, split_sentences)
from graphrag.config import Settings
from graphrag.data import (DEFAULT_CORPUS_SIZE, abstract_hash, article_id_for,
                           collect_articles, deduplicate, download_datasets,
                           normalize_scientific_paper, read_jsonl,
                           reproducible_sample, validate_corpus, write_jsonl)
from graphrag.embeddings import (EMBEDDING_DIM, MiniLMEmbedder,
                                 cosine_similarity, validate_embedding,
                                 validate_embeddings)
from graphrag.entities import (Entity, clean_display, entities_from_spans,
                               filter_entities, is_valid_entity,
                               normalize_entity_name)

LONG = ("Metformin improves glycemic control in patients with type 2 "
        "diabetes mellitus over twelve weeks of treatment. ")


def row(i, abstract=None, **kw):
    r = {"abstract": abstract if abstract is not None else LONG + f"Study number {i} reported outcomes.",
         "article": "full text", "section_names": "intro"}
    r.update(kw)
    return r


# ---------- 1. Corpus size: defaults, dedup, validation, provenance ----------

def test_default_corpus_size_is_5000_everywhere():
    assert DEFAULT_CORPUS_SIZE == 5000
    assert Settings().corpus_size == 5000
    assert inspect.signature(download_datasets).parameters["corpus_size"].default == 5000
    assert inspect.signature(reproducible_sample).parameters["n"].default == 5000


def test_collect_exactly_requested_size_and_stops():
    rows = [row(i) for i in range(50)]
    articles, counters = collect_articles(iter(rows), corpus_size=10)
    assert len(articles) == 10
    assert counters["rows_seen"] == 10  # stops early, does not drain stream


def test_collect_dedupes_by_id_and_by_normalized_abstract():
    base = LONG + "Results were significant."
    rows = [
        row(1, abstract=base),
        row(2, abstract=base),  # identical -> same article_id
        row(3, abstract=base.upper().replace(".", " .")),  # punct/case variant, diff id
        row(4, abstract=LONG + "Different ending entirely here."),
        row(5, abstract="too short"),
    ]
    articles, counters = collect_articles(iter(rows), corpus_size=2)
    assert len(articles) == 2
    assert counters["duplicate_article_id"] == 1
    assert counters["duplicate_abstract"] == 1
    assert counters["skipped_invalid"] == 0  # stopped before the short row


def test_collect_same_abstract_different_source_ids_deduped():
    rows = [row(1, id="aaa"), row(1, id="bbb"), row(2, id="ccc")]
    # row(1) twice = same abstract text under two source ids
    articles, counters = collect_articles(iter(rows), corpus_size=2)
    assert [a["article_id"] for a in articles] == ["aaa", "ccc"]
    assert counters["duplicate_abstract"] == 1


def test_collect_short_stream_raises_instead_of_silent_short_corpus():
    with pytest.raises(RuntimeError, match="Refusing to write a short corpus"):
        collect_articles(iter([row(1), row(2)]), corpus_size=5)
    with pytest.raises(ValueError):
        collect_articles(iter([]), corpus_size=0)


def test_collect_resume_from_existing():
    first, _ = collect_articles(iter([row(i) for i in range(3)]), corpus_size=3)
    more, counters = collect_articles(
        iter([row(i) for i in range(10)]), corpus_size=5, existing=first)
    assert len(more) == 5 and counters["resumed_from"] == 3
    assert len({a["article_id"] for a in more}) == 5


def test_collect_checkpoint_callback():
    seen = []
    collect_articles(iter([row(i) for i in range(10)]), corpus_size=6,
                     on_checkpoint=lambda recs: seen.append(len(recs)),
                     checkpoint_every=2)
    assert seen == [2, 4, 6]


def test_article_id_deterministic_and_not_fabricated_pmid():
    a = LONG + "Ending."
    assert article_id_for(a) == article_id_for(a)
    assert article_id_for(a).startswith("sp_")
    assert article_id_for(a, "12345") == "12345"


def test_normalize_honest_missing_metadata():
    rec = normalize_scientific_paper(row(1))
    assert rec["title"] is None and rec["pub_date"] is None
    assert rec["missing_fields"] == ["title", "pub_date"]
    assert rec["abstract_hash"] == abstract_hash(rec["abstract"])
    assert rec["source"] == "scientific_papers/pubmed"
    rec2 = normalize_scientific_paper(row(1, title="Real Title", pub_date="2020-01-01"))
    assert rec2["missing_fields"] == [] and rec2["title"] == "Real Title"


def test_abstract_hash_ignores_case_punct_whitespace():
    assert abstract_hash("Hello,  World!") == abstract_hash("hello world")
    assert abstract_hash("hello world") != abstract_hash("hello there")


def test_deduplicate_by_hash_and_key():
    recs = [normalize_scientific_paper(row(1, id="x")),
            normalize_scientific_paper(row(1, id="y")),
            normalize_scientific_paper(row(2, id="z"))]
    # key-only by default (backward compatible); hash dedup opt-in / in collect
    assert [r["article_id"] for r in deduplicate(recs)] == ["x", "y", "z"]
    assert [r["article_id"] for r in
            deduplicate(recs, dedupe_abstracts=True)] == ["x", "z"]
    assert deduplicate([{"abstract": "no id here"}]) == []


def test_validate_corpus_flags_6000_vs_5000():
    arts = [normalize_scientific_paper(row(i)) for i in range(6)]
    report = validate_corpus(arts, expected_count=5)
    assert not report["ok"]
    assert any("article_count 6 != expected 5" in e for e in report["errors"])
    ok = validate_corpus(arts, expected_count=6)
    assert ok["ok"] and ok["unique_article_ids"] == 6
    assert ok["missing_title"] == 6 and ok["warnings"]  # warning, not error
    json.dumps(report)  # JSON-serializable


def test_validate_corpus_duplicates_and_missing():
    a = normalize_scientific_paper(row(1))
    dup_id = dict(a, abstract=LONG + "Other text here for length padding ok.")
    dup_abstract = dict(a, article_id="different-id")
    report = validate_corpus([a, dup_id, dup_abstract, {"article_id": "", "abstract": ""}],
                             expected_count=4)
    assert not report["ok"]
    assert report["duplicate_article_ids"] == [a["article_id"]]
    assert report["duplicate_abstract_count"] == 1
    assert report["missing_article_id"] == 1 and report["missing_abstract"] == 1


def test_write_jsonl_atomic_roundtrip(tmp_path):
    path = tmp_path / "sub" / "articles.jsonl"
    assert write_jsonl([{"a": 1}, {"b": 2}], path) == 2
    assert list(read_jsonl(path)) == [{"a": 1}, {"b": 2}]
    assert not list(tmp_path.rglob("*.tmp"))


def test_download_reuses_valid_existing_without_network(tmp_path):
    processed = tmp_path / "processed"
    arts, _ = collect_articles(iter([row(i) for i in range(5)]), corpus_size=5)
    write_jsonl(arts, processed / "articles.jsonl")
    write_jsonl([{"pubid": "1", "question": "q?", "context": "c"}],
                processed / "pubmedqa.jsonl")
    stats = download_datasets(tmp_path, corpus_size=5, seed=42)
    assert stats["reused_existing"] is True
    assert stats["article_count"] == 5 and stats["validation"]["ok"]


def test_download_refuses_silent_overwrite_of_mismatched_corpus(tmp_path):
    processed = tmp_path / "processed"
    arts, _ = collect_articles(iter([row(i) for i in range(6)]), corpus_size=6)
    write_jsonl(arts, processed / "articles.jsonl")
    write_jsonl([{"pubid": "1", "question": "q?", "context": "c"}],
                processed / "pubmedqa.jsonl")
    with pytest.raises(RuntimeError, match="Refusing to overwrite"):
        download_datasets(tmp_path, corpus_size=5, seed=42)


def test_reproducible_sample_validation():
    with pytest.raises(ValueError):
        reproducible_sample([1, 2], n=0)


def test_config_validate_catches_bad_values():
    assert Settings().validate() == []
    assert any("corpus_size" in e for e in Settings(corpus_size=0).validate())
    assert any("embedding_dim" in e for e in Settings(embedding_dim=768).validate())
    assert any("chunk_token_limit" in e
               for e in Settings(chunk_token_limit=0).validate())


# ---------- 2. Chunkers ----------

def test_fixed_exact_100_no_overlap_no_loss():
    text = " ".join(f"w{i}" for i in range(1000))
    chunks = fixed_token_chunks("a1", text)
    assert [c.token_count for c in chunks] == [100] * 10
    assert " ".join(c.text for c in chunks) == text
    assert all(c.strategy == "fixed" for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(10))
    assert len({c.chunk_id for c in chunks}) == 10
    # boundary sizes
    assert [c.token_count for c in fixed_token_chunks("a", " ".join(["x"] * 100))] == [100]
    assert [c.token_count for c in fixed_token_chunks("a", " ".join(["x"] * 101))] == [100, 1]
    assert fixed_token_chunks("a", "   ") == []
    with pytest.raises(ValueError):
        fixed_token_chunks("a", "text", max_tokens=0)


def test_chunk_token_count_backward_compatible():
    c = Chunk("a", "a::fixed::0", "one two three", "fixed")
    assert c.token_count == 3
    d = c.to_dict()
    assert d["token_count"] == 3 and d["sentence_indices"] == []
    # rebuilt from old-style dict without token_count
    c2 = Chunk(d["article_id"], d["chunk_id"], d["text"], d["strategy"])
    assert c2.token_count == 3


def test_sentence_preserves_order_completeness_limit():
    sents = [f"Sentence number {i} contains several biomedical words here."
             for i in range(30)]
    text = " ".join(sents)
    chunks = sentence_boundary_chunks("a1", text, max_tokens=25)
    assert all(c.token_count <= 25 for c in chunks)
    assert " ".join(c.text for c in chunks) == text
    covered = [i for c in chunks for i in c.sentence_indices]
    assert covered == list(range(30))  # order + completeness, no dup/missing
    assert all(c.strategy == "sentence" for c in chunks)


def test_sentence_overlong_sentence_split_explicitly():
    long_sent = " ".join(f"W{i}" for i in range(250)) + "."
    text = f"Short intro sentence. {long_sent} Short closing sentence."
    chunks = sentence_boundary_chunks("a1", text, max_tokens=100)
    assert all(c.token_count <= 100 for c in chunks)
    assert " ".join(c.text for c in chunks).split() == text.split()
    pieces = [c for c in chunks if c.sentence_indices == (1,)]
    assert [c.token_count for c in pieces] == [100, 100, 50]


def test_sentence_no_terminal_period_and_empty():
    assert len(sentence_boundary_chunks("a", "No period at the end")) == 1
    assert sentence_boundary_chunks("a", "") == []


class TopicEmbedder:
    """Fake 384-d embedder: sentences about topic A vs B get orthogonal-ish
    vectors so clustering behaviour is deterministic in tests only."""
    def encode(self, texts):
        out = []
        for t in texts:
            v = [0.0] * EMBEDDING_DIM
            v[0 if "metformin" in t.lower() else 1] = 1.0
            out.append(v)
        return out


def semantic_text():
    a = [f"Metformin dose {i} lowered glucose levels in the cohort group."
         for i in range(6)]
    b = [f"Cardiovascular event {i} was recorded during follow up visits."
         for i in range(6)]
    # interleaved topics; each sentence ~10 tokens, total > 100
    return " ".join(x for pair in zip(a, b) for x in pair)


def test_semantic_completeness_provenance_labels():
    text = semantic_text()
    chunks = semantic_chunks("a1", text, TopicEmbedder(), max_tokens=100)
    assert chunks and all(c.strategy == "semantic" for c in chunks)
    assert all(c.cluster_id is not None for c in chunks)
    assert all(c.token_count <= 100 for c in chunks)
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    covered = sorted(i for c in chunks for i in c.sentence_indices)
    assert covered == list(range(len(split_sentences(text))))
    # no duplicated/missing sentence text
    assert sorted(" ".join(c.text for c in chunks).split()) == sorted(text.split())


def test_semantic_short_and_empty():
    assert semantic_chunks("a", "", TopicEmbedder()) == []
    one = semantic_chunks("a", "Only one short sentence.", TopicEmbedder())
    assert len(one) == 1 and one[0].cluster_id == 0 and one[0].token_count == 4
    two = semantic_chunks("a", "First sentence here. Second sentence here.",
                          TopicEmbedder())
    assert len(two) == 1 and two[0].sentence_indices == (0, 1)


def test_semantic_overlong_sentence_not_over_limit():
    long_sent = "Metformin " + " ".join(f"w{i}" for i in range(240)) + "."
    text = long_sent + " " + " ".join(
        f"Cardiovascular outcome {i} was measured carefully over time."
        for i in range(4))
    chunks = semantic_chunks("a1", text, TopicEmbedder(), max_tokens=100)
    assert all(c.token_count <= 100 for c in chunks)  # regression: was >100
    assert sorted(" ".join(c.text for c in chunks).split()) == sorted(text.split())
    assert all(c.cluster_id is not None for c in chunks)


def test_semantic_rejects_wrong_dim_and_wrong_count():
    class BadDim:
        def encode(self, texts):
            return [[0.0] * 768 for _ in texts]
    class BadCount:
        def encode(self, texts):
            return [[0.0] * EMBEDDING_DIM]
    with pytest.raises(ValueError, match="384"):
        semantic_chunks("a", semantic_text(), BadDim())
    with pytest.raises(ValueError, match="embeddings for"):
        semantic_chunks("a", semantic_text(), BadCount())


def test_chunk_article_labels_and_stats(embedder):
    art = {"article_id": "x", "abstract": semantic_text()}
    for strategy in ("fixed", "sentence", "semantic"):
        chunks = chunk_article(art, strategy, embedder, max_tokens=50)
        assert chunks and all(c.strategy == strategy for c in chunks)
        stats = chunk_stats(chunks)
        assert stats["duplicate_chunk_ids"] == 0
        assert stats["unique_chunk_ids"] == stats["chunk_count"]
        assert stats["max_chunk_tokens"] <= 50
        assert stats["strategies"] == [strategy]


# ---------- 3. Entities (pure, no SciSpacy) ----------

@pytest.mark.parametrize("bad", [
    "", "   ", "!!!", "(", ".", "-", "123", "2.5", "100%", "1/2", "3-5",
    "the", "in the", "et al", "and of", "study", "Results", "methods",
    "a", "ab", "mg",  # too-short lowercase fragments
])
def test_entity_filter_rejects_noise(bad):
    assert not is_valid_entity(bad)


@pytest.mark.parametrize("good", [
    "HIV", "DNA", "p53", "IL-6", "HbA1c", "BRCA1", "type 2 diabetes",
    "vitamin D3", "metformin", "Type 2 Diabetes Mellitus", "IL", "T2",
    "insulin resistance", "patients", "cells", "treatment",
    "  (diabetes).  ", "COVID-19", "SARS-CoV-2",
])
def test_entity_filter_keeps_biomedical_concepts(good):
    assert is_valid_entity(good)


def test_entity_normalization_and_display():
    assert clean_display("  (Type 2   Diabetes). ") == "Type 2 Diabetes"
    assert normalize_entity_name("  HbA1c ") == "hba1c"
    e = Entity("  Type 2 Diabetes ", "disease").normalized()
    assert e.name == "type 2 diabetes" and e.type == "DISEASE"
    assert e.display_name == "Type 2 Diabetes"


def test_filter_entities_dedupes_case_insensitively_preserving_display():
    ents = entities_from_spans([
        ("diabetes", "ENTITY"), ("Diabetes", "ENTITY"),
        ("DIABETES", "ENTITY"), ("HbA1c", "ENTITY"), ("hba1c", "ENTITY"),
        ("the", "ENTITY"), ("123", "ENTITY"), ("metformin", "ENTITY"),
    ])
    assert [e.name for e in ents] == ["diabetes", "hba1c", "metformin"]
    by_name = {e.name: e for e in ents}
    assert by_name["diabetes"].display_name in ("Diabetes", "DIABETES")
    assert by_name["hba1c"].display_name == "HbA1c"
    # types come from the model spans, never invented
    assert all(e.type == "ENTITY" for e in ents)
    typed = filter_entities([Entity("aspirin", "chemical")])
    assert typed[0].type == "CHEMICAL"


# ---------- 4. Embeddings ----------

def test_validate_embedding_dim_and_finiteness():
    validate_embedding([0.0] * 384)
    with pytest.raises(ValueError, match="768.*384|dim 768"):
        validate_embedding([0.0] * 768)
    with pytest.raises(ValueError, match="non-finite"):
        validate_embedding([math.nan] + [0.0] * 383)
    with pytest.raises(ValueError, match="non-finite"):
        validate_embedding([math.inf] + [0.0] * 383)
    with pytest.raises(ValueError):
        validate_embeddings([[0.0] * 384], expected_count=2)


def test_embedder_empty_input_does_not_load_model():
    emb = MiniLMEmbedder("nonexistent/model")
    assert emb.encode([]) == []  # would raise if it tried to load


def test_embedder_wrong_dim_model_clear_error():
    emb = MiniLMEmbedder("fake/model")

    class FakeModel:
        def get_sentence_embedding_dimension(self):
            return 768
        def encode(self, texts, **kw):
            return [[0.0] * 768 for _ in texts]
    emb._model = FakeModel()
    # _load returns preset model; encode-path validation must catch the dim
    with pytest.raises(ValueError, match="384"):
        emb.encode(["hello"])


def test_cosine_similarity_mismatch_and_zero():
    assert cosine_similarity([1.0, 0.0], [1.0, 0.0]) == 1.0
    assert cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0
    with pytest.raises(ValueError, match="length mismatch"):
        cosine_similarity([1.0], [1.0, 2.0])




