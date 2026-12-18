"""Dataset download / preprocessing.

Verified schemas (HF dataset cards, checked 2026-12-18):
- scientific_papers / pubmed config: fields article, abstract, section_names ONLY.
  No PubMed ID, title or publication date. ~119,924 train rows; multi-GB download.
- qiaojin/PubMedQA / pqa_labeled: pubid, question, context{contexts,labels,meshes},
  long_answer, final_decision. 1,000 expert-labelled rows.
Consequence: ID-based overlap between the two is IMPOSSIBLE as specified; article_id
for scientific_papers is a deterministic hash of the abstract (provenance, not a PMID).
Evaluation gold mapping therefore uses PubMedQA context text (see evaluation.py) and
any corpus change needs peher's approval (documented in IMPLEMENTATION_STATUS.md).
"""
from __future__ import annotations
import hashlib, json, random, re
from pathlib import Path
from typing import Iterable, Iterator

_WS = re.compile(r"\s+")

def clean_text(text: str | None) -> str:
    if not text:
        return ""
    # scientific_papers separates paragraphs with literal \n markers / newlines
    text = text.replace("\\n", " ").replace("\n", " ")
    return _WS.sub(" ", text).strip()

def article_id_for(abstract: str, source_id: str | None = None) -> str:
    if source_id:
        return str(source_id)
    return "sp_" + hashlib.sha256(clean_text(abstract).lower().encode()).hexdigest()[:16]

def normalize_scientific_paper(row: dict) -> dict | None:
    abstract = clean_text(row.get("abstract"))
    if len(abstract) < 50:  # missing/too-short abstract
        return None
    return {"article_id": article_id_for(abstract, row.get("id") or row.get("pubid")),
            "title": clean_text(row.get("title")) or None,
            "pub_date": row.get("pub_date") or row.get("pubDate") or None,
            "abstract": abstract,
            "section_names": clean_text(row.get("section_names")) or None,
            "source": "scientific_papers/pubmed"}

def normalize_pubmedqa(row: dict) -> dict | None:
    q = clean_text(row.get("question"))
    if not q or row.get("pubid") is None:
        return None
    ctx = row.get("context") or {}
    contexts = ctx.get("contexts", []) if isinstance(ctx, dict) else [str(ctx)]
    return {"pubid": str(row["pubid"]), "question": q,
            "context": clean_text(" ".join(contexts)),
            "context_labels": ctx.get("labels", []) if isinstance(ctx, dict) else [],
            "meshes": ctx.get("meshes", []) if isinstance(ctx, dict) else [],
            "long_answer": clean_text(row.get("long_answer")),
            "final_decision": row.get("final_decision")}

def deduplicate(records: Iterable[dict], key: str = "article_id") -> list[dict]:
    seen, out = set(), []
    for r in records:
        k = r.get(key)
        if k and k not in seen:
            seen.add(k); out.append(r)
    return out

def reproducible_sample(records: list[dict], n: int = 5000, seed: int = 42) -> list[dict]:
    if n >= len(records):
        return list(records)
    return random.Random(seed).sample(records, n)

def overlap_report(articles: list[dict], qa: list[dict]) -> dict:
    """Honest overlap check: ID overlap + exact context-in-abstract text overlap."""
    art_ids = {a["article_id"] for a in articles}
    id_overlap = sum(1 for q in qa if q["pubid"] in art_ids)
    abstracts = [a["abstract"].lower() for a in articles]
    text_overlap = sum(1 for q in qa if q["context"] and
                       any(q["context"][:200].lower() in ab for ab in abstracts))
    return {"articles": len(articles), "qa": len(qa),
            "id_overlap": id_overlap, "context_text_overlap": text_overlap,
            "note": "scientific_papers has no PMID; id_overlap expected 0 unless corpus source changes."}

def write_jsonl(records: Iterable[dict], path: Path) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n"); n += 1
    return n

def read_jsonl(path: Path) -> Iterator[dict]:
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def dataset_stats(articles: list[dict], qa: list[dict] | None = None) -> dict:
    lens = [len(a["abstract"].split()) for a in articles]
    stats = {"article_count": len(articles),
             "unique_article_ids": len({a["article_id"] for a in articles}),
             "missing_title": sum(1 for a in articles if not a.get("title")),
             "missing_pub_date": sum(1 for a in articles if not a.get("pub_date")),
             "abstract_words_mean": round(sum(lens) / len(lens), 2) if lens else 0,
             "abstract_words_min": min(lens) if lens else 0,
             "abstract_words_max": max(lens) if lens else 0}
    if qa is not None:
        stats["qa_count"] = len(qa)
        stats["overlap"] = overlap_report(articles, qa)
    return stats

def download_datasets(data_dir: Path, corpus_size: int = 5000, seed: int = 42,
                      streaming: bool = True) -> dict:
    """Real HF download. Streaming avoids the multi-GB full scientific_papers pull:
    we reservoir-sample deterministically from the stream head + shuffle buffer.
    Raises ImportError with guidance if `datasets` is not installed."""
    try:
        from datasets import load_dataset
    except ImportError as e:
        raise ImportError("Install requirements.txt first: pip install datasets") from e
    # PubMedQA first (small, 1k rows). PDF names it pubmed_qa/pqa_labeled;
    # current HF id is qiaojin/PubMedQA. Try PDF name first, then canonical id.
    qa_ds = None
    for name in ("pubmed_qa", "qiaojin/PubMedQA"):
        try:
            qa_ds = load_dataset(name, "pqa_labeled", split="train"); break
        except Exception:
            continue
    if qa_ds is None:
        raise RuntimeError("Could not load PubMedQA pqa_labeled from Hugging Face")
    qa = [r for r in (normalize_pubmedqa(dict(x)) for x in qa_ds) if r]
    # Abstracts: PDF names alexaapo/scientific_papers; fall back to scientific_papers.
    # Stream + shuffle buffer for reproducible sampling without multi-GB download.
    sp = None
    for name in ("alexaapo/scientific_papers", "scientific_papers"):
        try:
            sp = load_dataset(name, "pubmed", split="train", streaming=streaming); break
        except Exception:
            continue
    if sp is None:
        raise RuntimeError("Could not load scientific_papers/pubmed from Hugging Face")
    if streaming:
        sp = sp.shuffle(seed=seed, buffer_size=10_000)
    articles: list[dict] = []
    seen: set[str] = set()
    for row in sp:
        rec = normalize_scientific_paper(dict(row))
        if rec and rec["article_id"] not in seen:
            seen.add(rec["article_id"]); articles.append(rec)
            if len(articles) >= corpus_size:
                break
    write_jsonl(articles, data_dir / "processed" / "articles.jsonl")
    write_jsonl(qa, data_dir / "processed" / "pubmedqa.jsonl")
    stats = dataset_stats(articles, qa)
    (data_dir / "processed" / "dataset_stats.json").write_text(json.dumps(stats, indent=2))
    return stats
