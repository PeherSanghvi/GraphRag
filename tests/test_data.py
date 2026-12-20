from graphrag.data import (clean_text, deduplicate, normalize_pubmedqa,
                           normalize_scientific_paper, overlap_report,
                           reproducible_sample, dataset_stats)

def test_clean_and_normalize():
    assert clean_text("a\\n  b\n c") == "a b c"
    rec = normalize_scientific_paper({"abstract": "word " * 30, "article": "x",
                                      "section_names": "intro"})
    assert rec["article_id"].startswith("sp_") and rec["title"] is None
    assert normalize_scientific_paper({"abstract": "too short"}) is None

def test_pubmedqa_normalize():
    rec = normalize_pubmedqa({"pubid": 123, "question": "Does X work?",
        "context": {"contexts": ["Background text.", "Methods text."],
                    "labels": ["BACKGROUND"], "meshes": ["Diabetes"]},
        "long_answer": "Yes it does.", "final_decision": "yes"})
    assert rec["pubid"] == "123" and "Background" in rec["context"]

def test_dedup_sample_stats_overlap():
    arts = [{"article_id": f"a{i}", "title": None, "pub_date": None,
             "abstract": "alpha beta gamma " * 10} for i in range(10)]
    assert len(deduplicate(arts + arts[:3])) == 10
    assert reproducible_sample(arts, 5, 42) == reproducible_sample(arts, 5, 42)
    stats = dataset_stats(arts)
    assert stats["article_count"] == 10 and stats["missing_title"] == 10
    report = overlap_report(arts, [{"pubid": "999", "context": "not present " * 30}])
    assert report["id_overlap"] == 0  # scientific_papers has no PMID




