"""Corpus-repair tests (2026-12-19): peher approved rebuilding the corpus
to exactly 5,000 scientific_papers/pubmed abstracts after her local
articles.jsonl was verified to contain 5,000 corpus records + 1,000
locally merged pubmedqa/context gold articles. Scaled-down counts here;
no network, no Neo4j (fake Cypher runner for the reset guard)."""
import json
import subprocess
import sys
from pathlib import Path

import pytest

from graphrag.data import (CORPUS_SOURCE, read_jsonl, repair_corpus,
                           stale_chunk_article_ids, validate_corpus,
                           write_jsonl)
from graphrag.graph import GraphStore

LONG = ("Metformin improves glycemic control in patients with type 2 "
        "diabetes mellitus over twelve weeks of treatment. ")


def corpus_record(i):
    return {"article_id": f"sp_{i}", "title": None, "pub_date": None,
            "abstract": LONG + f"Corpus study number {i} reported outcomes.",
            "source": CORPUS_SOURCE}


def qa_context_record(i):
    return {"article_id": f"qa_{i}", "title": None, "pub_date": None,
            "abstract": LONG + f"Gold context number {i} for evaluation.",
            "source": "pubmedqa/context"}


def write_mixed(tmp_path, n_corpus=3, n_qa=2):
    processed = tmp_path / "processed"
    write_jsonl([corpus_record(i) for i in range(n_corpus)]
                + [qa_context_record(i) for i in range(n_qa)],
                processed / "articles.jsonl")
    write_jsonl([{"pubid": "1", "question": "q?", "context": "c"}],
                processed / "pubmedqa.jsonl")
    return processed


# ---------- validation root-cause message ----------

def test_validation_names_non_corpus_source_and_repair_command():
    arts = [corpus_record(i) for i in range(3)] + [qa_context_record(0)]
    report = validate_corpus(arts, expected_count=3)
    assert not report["ok"]
    joined = " ".join(report["errors"])
    assert "pubmedqa/context" in joined
    assert "scripts/repair_corpus.py --apply" in joined
    assert report["non_corpus_sources"] == {"pubmedqa/context": 1}
    assert report["sources"] == {CORPUS_SOURCE: 3, "pubmedqa/context": 1}
    json.dumps(report)


def test_validation_clean_corpus_still_ok():
    report = validate_corpus([corpus_record(i) for i in range(3)],
                             expected_count=3)
    assert report["ok"] and report["non_corpus_sources"] == {}


# ---------- repair: dry-run / apply / idempotent / refusals ----------

def test_repair_dry_run_writes_nothing(tmp_path):
    processed = write_mixed(tmp_path)
    before = (processed / "articles.jsonl").read_bytes()
    report = repair_corpus(processed, expected_count=3)  # dry-run default
    assert report["ok"] and report["dry_run"] and not report["applied"]
    assert report["before_count"] == 5 and report["kept_count"] == 3
    assert report["removed_count"] == 2
    assert report["removed_sources"] == {"pubmedqa/context": 2}
    assert (processed / "articles.jsonl").read_bytes() == before
    assert not (processed / "removed_non_corpus_records.jsonl").exists()
    assert not list(tmp_path.glob("processed_backup_*"))


def test_repair_apply_backs_up_preserves_removed_and_validates(tmp_path):
    processed = write_mixed(tmp_path)
    report = repair_corpus(processed, expected_count=3, apply=True)
    assert report["ok"] and report["applied"] and not report["dry_run"]
    kept = list(read_jsonl(processed / "articles.jsonl"))
    assert [a["article_id"] for a in kept] == ["sp_0", "sp_1", "sp_2"]
    assert validate_corpus(kept, expected_count=3)["ok"]
    removed = list(read_jsonl(Path(report["removed_path"])))
    assert [a["article_id"] for a in removed] == ["qa_0", "qa_1"]  # preserved
    backup = Path(report["backup_dir"])
    assert backup.parent == tmp_path and "processed_backup_" in backup.name
    assert len(list(read_jsonl(backup / "articles.jsonl"))) == 5  # original
    assert (backup / "pubmedqa.jsonl").exists()
    assert (processed / "corpus_repair_report.json").exists()
    assert json.loads((processed / "validation_report.json")
                      .read_text())["ok"]


def test_repair_idempotent_second_apply_is_noop(tmp_path):
    processed = write_mixed(tmp_path)
    first = repair_corpus(processed, expected_count=3, apply=True)
    assert first["applied"]
    kept_bytes = (processed / "articles.jsonl").read_bytes()
    removed_bytes = Path(first["removed_path"]).read_bytes()
    second = repair_corpus(processed, expected_count=3, apply=True)
    assert second["ok"] and second["already_clean"] and not second["applied"]
    assert second["removed_count"] == 0
    assert (processed / "articles.jsonl").read_bytes() == kept_bytes
    assert Path(first["removed_path"]).read_bytes() == removed_bytes


def test_repair_wrong_kept_count_refuses_and_changes_nothing(tmp_path):
    processed = write_mixed(tmp_path, n_corpus=2, n_qa=2)  # kept 2 != 3
    before = (processed / "articles.jsonl").read_bytes()
    report = repair_corpus(processed, expected_count=3, apply=True)
    assert not report["ok"] and not report["applied"] and report["errors"]
    assert (processed / "articles.jsonl").read_bytes() == before
    assert not list(tmp_path.glob("processed_backup_*"))


def test_repair_duplicate_kept_abstracts_refuses(tmp_path):
    processed = tmp_path / "processed"
    dup = corpus_record(0)
    write_jsonl([dup, dict(dup, article_id="sp_other"), corpus_record(1),
                 qa_context_record(0)], processed / "articles.jsonl")
    report = repair_corpus(processed, expected_count=3, apply=True)
    assert not report["ok"] and report["errors"]
    assert len(list(read_jsonl(processed / "articles.jsonl"))) == 4


def test_repair_missing_file_and_bad_expected_count(tmp_path):
    assert not repair_corpus(tmp_path / "processed", expected_count=3)["ok"]
    processed = write_mixed(tmp_path)
    assert not repair_corpus(processed, expected_count=0, apply=True)["ok"]


def test_repair_cli_dry_run_then_apply(tmp_path):
    write_mixed(tmp_path)
    root = Path(__file__).resolve().parents[1]
    cmd = [sys.executable, "scripts/repair_corpus.py",
           "--data-dir", str(tmp_path), "--expected-count", "3"]
    dry = subprocess.run(cmd, cwd=root, capture_output=True, text=True)
    assert dry.returncode == 0 and "DRY-RUN" in dry.stdout
    assert len(list(read_jsonl(tmp_path / "processed" / "articles.jsonl"))) == 5
    applied = subprocess.run(cmd + ["--apply"], cwd=root,
                             capture_output=True, text=True)
    assert applied.returncode == 0 and "REPAIRED" in applied.stdout
    assert len(list(read_jsonl(tmp_path / "processed" / "articles.jsonl"))) == 3


# ---------- stale chunks cannot resurrect removed articles ----------

def test_stale_chunk_article_ids():
    articles = [corpus_record(i) for i in range(3)]
    chunks = [{"article_id": "sp_0"}, {"article_id": "qa_0"},
              {"article_id": "qa_1"}, {"article_id": "sp_1"}]
    assert stale_chunk_article_ids(chunks, articles) == ["qa_0", "qa_1"]
    assert stale_chunk_article_ids(chunks[:1], articles) == []


# ---------- graph reset guard ----------

class FakeResetGraph(GraphStore):
    """In-memory label counts; records every query (tests only)."""

    def __init__(self, counts):
        super().__init__(driver=object())
        self.counts = dict(counts)
        self.queries = []

    def stats(self):
        total = sum(self.counts.values())
        return {"articles": self.counts.get("Article", 0),
                "chunks": self.counts.get("Chunk", 0),
                "entities": self.counts.get("Entity", 0),
                "unique_entities": self.counts.get("Entity", 0),
                "relationships": total,
                "chunks_by_strategy": {}, "relationships_by_type": {}}

    def run(self, query, **params):
        self.queries.append(query)
        for label in ("Chunk", "Entity", "Article"):
            if f"(n:{label})" in query:
                if "count(n)" in query:
                    return [{"n": self.counts.get(label, 0)}]
                assert "DETACH DELETE" in query
                self.counts[label] = max(
                    0, self.counts.get(label, 0) - params["batch"])
                return []
        raise AssertionError(f"unexpected query: {query}")


def test_reset_graph_refuses_without_confirmation():
    graph = FakeResetGraph({"Article": 6000, "Chunk": 28285, "Entity": 87243})
    with pytest.raises(ValueError, match="refused"):
        graph.reset_graph_data()  # confirm=False default
    assert graph.queries == []  # nothing even queried, let alone deleted
    assert graph.counts["Article"] == 6000


def test_reset_graph_confirmed_deletes_only_graph_labels_batched():
    graph = FakeResetGraph({"Article": 5, "Chunk": 12, "Entity": 7})
    result = graph.reset_graph_data(confirm=True, batch=5)
    assert result["deleted"] == {"Chunk": 12, "Entity": 7, "Article": 5}
    assert result["before"]["articles"] == 5
    assert result["after"]["articles"] == 0
    assert result["after"]["chunks"] == 0
    assert all("DETACH DELETE" in q or "count(n)" in q
               for q in graph.queries)
    assert not any("DROP" in q or "CONSTRAINT" in q for q in graph.queries)




