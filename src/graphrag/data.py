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

Corpus-size audit (2026-12-19): every default here / in config.py /
scripts/download_data.py was already 5,000 (per PDF) and PubMedQA rows are
NEVER merged into the article corpus (separate file). Root cause of the
6,000-article corpus on peher's machine was then verified from her local
validation output: articles.jsonl contained 5,000
``source=scientific_papers/pubmed`` records + 1,000
``source=pubmedqa/context`` records merged locally (this code never creates
that source). PubMedQA contexts are the evaluation gold articles, so keeping
them in the corpus would bias evaluation. Peher approved the correct path on
2026-12-19: rebuild to exactly 5,000 corpus abstracts. ``repair_corpus()``
below separates non-corpus records out (preserved, never deleted) with a
timestamped backup, dry-run by default and idempotent; validation now names
non-corpus sources as the root cause and points at the repair command.
This module also records provenance (dataset_manifest.json), validates counts /
unique IDs / duplicate abstracts / missing fields (validation_report.json),
refuses to silently overwrite a mismatched existing corpus, and is
resumable (partial checkpoint) + idempotent (matching corpus is reused).
"""
from __future__ import annotations
import hashlib, json, os, random, re, shutil
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator

DEFAULT_CORPUS_SIZE = 5000  # PDF spec: 5,000 PubMed abstracts
CORPUS_SOURCE = "scientific_papers/pubmed"
REPAIR_COMMAND = "python scripts/repair_corpus.py --apply"
_WS = re.compile(r"\s+")
_NON_ALNUM = re.compile(r"[^a-z0-9]+")

def clean_text(text: str | None) -> str:
    if not text:
        return ""
    # scientific_papers separates paragraphs with literal \n markers / newlines
    text = text.replace("\\n", " ").replace("\n", " ")
    return _WS.sub(" ", text).strip()

def normalized_abstract_text(abstract: str) -> str:
    """Strong normalization for duplicate detection: case, whitespace and
    punctuation differences do not make two abstracts distinct."""
    return _NON_ALNUM.sub(" ", clean_text(abstract).lower()).strip()

def abstract_hash(abstract: str) -> str:
    """Hash of the normalized abstract text; the duplicate-detection key."""
    return hashlib.sha256(normalized_abstract_text(abstract).encode()).hexdigest()

def article_id_for(abstract: str, source_id: str | None = None) -> str:
    """Deterministic ID. Formula intentionally unchanged from the original
    build (sha256 of cleaned, lowercased abstract, 16 hex chars) so IDs stay
    stable against the already-ingested graph; it is NOT a PubMed ID."""
    if source_id:
        return str(source_id)
    return "sp_" + hashlib.sha256(clean_text(abstract).lower().encode()).hexdigest()[:16]

def normalize_scientific_paper(row: dict) -> dict | None:
    abstract = clean_text(row.get("abstract"))
    if len(abstract) < 50:  # missing/too-short abstract
        return None
    title = clean_text(row.get("title")) or None
    pub_date = row.get("pub_date") or row.get("pubDate") or None
    # Honest metadata: absent fields stay None and are named in missing_fields.
    # They are never fabricated (scientific_papers/pubmed has neither field).
    missing = [name for name, val in (("title", title), ("pub_date", pub_date))
               if not val]
    return {"article_id": article_id_for(abstract, row.get("id") or row.get("pubid")),
            "title": title,
            "pub_date": pub_date,
            "abstract": abstract,
            "abstract_hash": abstract_hash(abstract),
            "section_names": clean_text(row.get("section_names")) or None,
            "missing_fields": missing,
            "source": CORPUS_SOURCE}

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
            "final_decision": row.get("final_decision"),
            "source": "qiaojin/PubMedQA/pqa_labeled"}

def deduplicate(records: Iterable[dict], key: str = "article_id",
                dedupe_abstracts: bool = False) -> list[dict]:
    """Dedupe by `key`. With dedupe_abstracts=True, also dedupe by
    normalized-abstract hash, so the same abstract under two different
    source IDs is kept once (used by collect_articles / resume seeding).
    Default stays key-only for backward compatibility. Records with no key
    are dropped (they cannot be identified or merged)."""
    seen_keys, seen_hashes, out = set(), set(), []
    for r in records:
        k = r.get(key)
        if not k or k in seen_keys:
            continue
        h = None
        if dedupe_abstracts:
            h = r.get("abstract_hash") or (abstract_hash(r["abstract"])
                                           if r.get("abstract") else None)
        if h and h in seen_hashes:
            continue
        seen_keys.add(k)
        if h:
            seen_hashes.add(h)
        out.append(r)
    return out

def reproducible_sample(records: list[dict], n: int = DEFAULT_CORPUS_SIZE,
                        seed: int = 42) -> list[dict]:
    if n <= 0:
        raise ValueError(f"sample size must be positive, got {n}")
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
    """Atomic write (tmp file + os.replace): a crash mid-write can never
    leave a truncated JSONL that later stages silently consume."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    n = 0
    with tmp.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n"); n += 1
    os.replace(tmp, path)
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

def validate_corpus(articles: list[dict], expected_count: int | None = None,
                    qa: list[dict] | None = None) -> dict:
    """Validation report (JSON-serializable) usable locally on any existing
    articles.jsonl without downloading anything. `ok` is False on hard
    errors (wrong count vs expected, duplicate IDs/abstracts, empty or
    missing abstracts/IDs); missing title/pub_date is a warning only, since
    the source dataset genuinely lacks them."""
    ids = [a.get("article_id") for a in articles]
    hashes = [a.get("abstract_hash") or (abstract_hash(a["abstract"])
                                         if a.get("abstract") else None)
              for a in articles]
    dup_ids = sorted(k for k, c in Counter(i for i in ids if i).items() if c > 1)
    dup_hashes = sorted(k for k, c in Counter(h for h in hashes if h).items() if c > 1)
    errors, warnings = [], []
    sources = Counter(a.get("source") or "unknown" for a in articles)
    non_corpus = {s: n for s, n in sorted(sources.items())
                  if s not in (CORPUS_SOURCE, "unknown")}
    if non_corpus:
        detail = ", ".join(f"{n} record(s) with source={s!r}"
                            for s, n in non_corpus.items())
        errors.append(
            f"non-corpus records in articles.jsonl: {detail}. Root cause: "
            "records that are not scientific_papers/pubmed abstracts were "
            "merged into the corpus (PubMedQA contexts are evaluation gold "
            "articles and must not be in the corpus). Repair with: "
            f"{REPAIR_COMMAND} (dry-run first without --apply; non-corpus "
            "records are preserved in a separate file, not deleted)")
    if sources.get("unknown"):
        warnings.append(f"{sources['unknown']} record(s) have no source field; "
                        "provenance cannot be verified for them")
    if expected_count is not None and len(articles) != expected_count:
        errors.append(f"article_count {len(articles)} != expected {expected_count}")
    if dup_ids:
        errors.append(f"{len(dup_ids)} duplicate article_id(s)")
    if dup_hashes:
        errors.append(f"{len(dup_hashes)} duplicate abstract(s) by normalized-text hash")
    missing_id = sum(1 for i in ids if not i)
    missing_abstract = sum(1 for a in articles if not clean_text(a.get("abstract")))
    if missing_id:
        errors.append(f"{missing_id} record(s) missing article_id")
    if missing_abstract:
        errors.append(f"{missing_abstract} record(s) missing/empty abstract")
    missing_title = sum(1 for a in articles if not a.get("title"))
    missing_pub_date = sum(1 for a in articles if not a.get("pub_date"))
    if missing_title:
        warnings.append(f"{missing_title} record(s) missing title "
                        "(expected: scientific_papers/pubmed has no title field)")
    if missing_pub_date:
        warnings.append(f"{missing_pub_date} record(s) missing pub_date "
                        "(expected: scientific_papers/pubmed has no pub_date field)")
    report = {"ok": not errors, "errors": errors, "warnings": warnings,
              "article_count": len(articles), "expected_count": expected_count,
              "unique_article_ids": len({i for i in ids if i}),
              "duplicate_article_ids": dup_ids[:20],
              "duplicate_abstract_count": len(dup_hashes),
              "duplicate_abstract_hashes": dup_hashes[:20],
              "missing_article_id": missing_id,
              "missing_abstract": missing_abstract,
              "missing_title": missing_title,
              "missing_pub_date": missing_pub_date,
              "sources": dict(sources),
              "non_corpus_sources": non_corpus}
    if qa is not None:
        report["qa_count"] = len(qa)
        report["qa_unique_pubids"] = len({q.get("pubid") for q in qa if q.get("pubid")})
    return report

def stale_chunk_article_ids(chunks: Iterable[dict],
                            articles: Iterable[dict]) -> list[str]:
    """Article IDs referenced by chunk rows but absent from the corpus.
    Non-empty means the chunk files were built from a different (e.g. the
    old 6,000-record) corpus and must be rebuilt before ingestion —
    ingesting them would resurrect removed articles (ingest MERGEs Article
    nodes for every chunk's article_id)."""
    corpus_ids = {a.get("article_id") for a in articles}
    return sorted({c.get("article_id") for c in chunks
                   if c.get("article_id") not in corpus_ids})


def repair_corpus(processed_dir: Path,
                  expected_count: int = DEFAULT_CORPUS_SIZE,
                  apply: bool = False,
                  backup_dir: Path | None = None,
                  now: datetime | None = None) -> dict:
    """Separate a mixed-source articles.jsonl back to the PDF corpus.

    Keeps exactly the ``source=scientific_papers/pubmed`` records; every
    other record (e.g. locally merged ``pubmedqa/context`` gold articles) is
    moved to ``removed_non_corpus_records.jsonl`` — preserved, never
    deleted. Dry-run by default (``apply=False`` writes nothing). Applying
    first copies the current processed files to a timestamped backup
    directory (``processed_backup_YYYYMMDD_HHMMSS`` next to ``processed/``,
    or ``backup_dir`` if given) and refuses to proceed if the backup cannot
    be created or if the kept records do not validate at exactly
    ``expected_count`` (unique IDs, no duplicate abstracts). Idempotent:
    an already-clean corpus is a no-op success, even with ``apply=True``.
    Returns a JSON-serializable report; ``ok`` False means nothing was
    changed and the report says why."""
    processed = Path(processed_dir)
    articles_path = processed / "articles.jsonl"
    stamp = (now or datetime.now(timezone.utc)).strftime("%Y%m%d_%H%M%S")
    report: dict = {"ok": False, "applied": False, "dry_run": not apply,
                    "expected_count": expected_count,
                    "articles_path": str(articles_path),
                    "backup_dir": None, "removed_path": None,
                    "already_clean": False, "errors": []}
    if expected_count <= 0:
        report["errors"].append(f"expected_count must be positive, got {expected_count}")
        return report
    if not articles_path.exists():
        report["errors"].append(f"{articles_path} not found; nothing to repair. "
                                "Run scripts/download_data.py first.")
        return report
    articles = list(read_jsonl(articles_path))
    kept = [a for a in articles if a.get("source") == CORPUS_SOURCE]
    removed = [a for a in articles if a.get("source") != CORPUS_SOURCE]
    report.update({
        "before_count": len(articles),
        "before_sources": dict(Counter(a.get("source") or "unknown"
                                       for a in articles)),
        "kept_count": len(kept),
        "removed_count": len(removed),
        "removed_sources": dict(Counter(a.get("source") or "unknown"
                                        for a in removed)),
    })
    kept_validation = validate_corpus(kept, expected_count=expected_count)
    report["kept_validation"] = kept_validation
    if not kept_validation["ok"]:
        report["errors"].append(
            f"kept {CORPUS_SOURCE} records do not validate at exactly "
            f"{expected_count}: {kept_validation['errors']}. Refusing to "
            "change anything — re-download with scripts/download_data.py "
            "--force (after a backup) or investigate the corpus first.")
        return report
    if not removed:
        report.update({"ok": True, "already_clean": True})
        return report
    if not apply:
        report["ok"] = True
        report["next_step"] = (f"dry-run only, nothing written. Re-run with "
                               f"--apply ({REPAIR_COMMAND}) to separate the "
                               f"{len(removed)} non-corpus record(s).")
        return report
    # Apply: backup first, abort if it cannot be created/verified.
    backup = Path(backup_dir) if backup_dir else (
        processed.parent / f"processed_backup_{stamp}")
    suffix = 1
    while backup.exists() and any(backup.iterdir()):
        suffix += 1
        backup = processed.parent / f"processed_backup_{stamp}_{suffix}"
    try:
        backup.mkdir(parents=True, exist_ok=True)
        for name in ("articles.jsonl", "pubmedqa.jsonl", "dataset_stats.json",
                     "dataset_manifest.json", "validation_report.json"):
            src = processed / name
            if src.exists():
                shutil.copy2(src, backup / name)
        if not (backup / "articles.jsonl").exists() or \
                (backup / "articles.jsonl").stat().st_size != articles_path.stat().st_size:
            raise OSError("backup copy of articles.jsonl missing or truncated")
    except OSError as e:
        report["errors"].append(f"backup failed ({e}); refusing to modify "
                                "the corpus without a recoverable backup.")
        return report
    report["backup_dir"] = str(backup)
    removed_path = processed / "removed_non_corpus_records.jsonl"
    if removed_path.exists():
        removed_path = processed / f"removed_non_corpus_records_{stamp}.jsonl"
    write_jsonl(removed, removed_path)
    report["removed_path"] = str(removed_path)
    write_jsonl(kept, articles_path)
    after = validate_corpus(list(read_jsonl(articles_path)),
                            expected_count=expected_count)
    report["after_validation"] = after
    if not after["ok"]:  # pre-validated, so this means disk corruption: roll back
        shutil.copy2(backup / "articles.jsonl", articles_path)
        report["errors"].append(
            f"post-repair validation failed {after['errors']}; original "
            f"articles.jsonl restored from {backup}.")
        return report
    qa_path = processed / "pubmedqa.jsonl"
    qa = list(read_jsonl(qa_path)) if qa_path.exists() else None
    (processed / "validation_report.json").write_text(
        json.dumps(validate_corpus(kept, expected_count=expected_count, qa=qa),
                   indent=2), encoding="utf-8")
    (processed / "dataset_stats.json").write_text(
        json.dumps(dataset_stats(kept, qa), indent=2), encoding="utf-8")
    report.update({"ok": True, "applied": True,
                   "repaired_at_utc": (now or datetime.now(timezone.utc)).isoformat(),
                   "next_steps": [
                       "chunk files built from the old corpus are stale: "
                       "rebuild all strategies (python scripts/build_chunks.py)",
                       "reset the stale Neo4j graph data (python "
                       "scripts/ingest_graph.py --reset-graph "
                       "--confirm-reset-graph) after a Neo4j backup/export",
                       "re-ingest fixed+sentence+semantic, then validate"]})
    (processed / "corpus_repair_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    return report


def collect_articles(rows: Iterable[dict], corpus_size: int,
                     existing: Iterable[dict] = (),
                     on_checkpoint=None, checkpoint_every: int = 250
                     ) -> tuple[list[dict], dict]:
    """Pure collection core of the download (testable without HF/network):
    normalize, dedupe by article_id AND normalized-abstract hash, stop at
    exactly corpus_size. `existing` seeds a resumed run. Returns
    (articles, counters). Raises if the stream ends before corpus_size —
    a short corpus must never be written silently."""
    if corpus_size <= 0:
        raise ValueError(f"corpus_size must be positive, got {corpus_size}")
    articles = deduplicate(existing, dedupe_abstracts=True)[:corpus_size]
    seen_ids = {a["article_id"] for a in articles}
    seen_hashes = {a.get("abstract_hash") or abstract_hash(a["abstract"])
                   for a in articles}
    counters = {"rows_seen": 0, "skipped_invalid": 0,
                "duplicate_article_id": 0, "duplicate_abstract": 0,
                "resumed_from": len(articles)}
    for row in rows:
        if len(articles) >= corpus_size:
            break
        counters["rows_seen"] += 1
        rec = normalize_scientific_paper(dict(row))
        if rec is None:
            counters["skipped_invalid"] += 1
            continue
        if rec["article_id"] in seen_ids:
            counters["duplicate_article_id"] += 1
            continue
        if rec["abstract_hash"] in seen_hashes:
            counters["duplicate_abstract"] += 1
            continue
        seen_ids.add(rec["article_id"]); seen_hashes.add(rec["abstract_hash"])
        articles.append(rec)
        if on_checkpoint and len(articles) % checkpoint_every == 0:
            on_checkpoint(list(articles))
    if len(articles) < corpus_size:
        raise RuntimeError(
            f"stream exhausted after {counters['rows_seen']} rows: collected "
            f"{len(articles)} unique articles, requested {corpus_size}. "
            "Refusing to write a short corpus silently.")
    return articles, counters

def _load_existing(processed: Path) -> tuple[list[dict], list[dict], dict | None]:
    articles = (list(read_jsonl(processed / "articles.jsonl"))
                if (processed / "articles.jsonl").exists() else [])
    qa = (list(read_jsonl(processed / "pubmedqa.jsonl"))
          if (processed / "pubmedqa.jsonl").exists() else [])
    manifest = None
    mp = processed / "dataset_manifest.json"
    if mp.exists():
        try:
            manifest = json.loads(mp.read_text(encoding="utf-8"))
        except (ValueError, OSError):
            manifest = None
    return articles, qa, manifest

def download_datasets(data_dir: Path, corpus_size: int = DEFAULT_CORPUS_SIZE,
                      seed: int = 42, streaming: bool = True,
                      force: bool = False) -> dict:
    """Real HF download. Streaming avoids the multi-GB full scientific_papers pull.

    Idempotent: an existing corpus that already validates at the requested
    size/seed is reused with no network access. Non-destructive: an existing
    corpus of a different size is never silently overwritten (pass force=True
    after backing it up). Resumable: progress is checkpointed to
    articles.partial.jsonl and a later run continues from it.
    Raises ImportError with guidance if `datasets` is not installed."""
    if corpus_size <= 0:
        raise ValueError(f"corpus_size must be positive, got {corpus_size}")
    processed = Path(data_dir) / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    existing, existing_qa, manifest = _load_existing(processed)
    if existing and not force:
        report = validate_corpus(existing, expected_count=corpus_size,
                                 qa=existing_qa or None)
        seed_ok = manifest is None or manifest.get("seed") in (None, seed)
        if report["ok"] and seed_ok and existing_qa:
            stats = dataset_stats(existing, existing_qa)
            stats.update({"reused_existing": True, "validation": report,
                          "provenance": manifest})
            return stats
        if len(existing) != corpus_size or not seed_ok:
            raise RuntimeError(
                f"existing corpus has {len(existing)} articles "
                f"(manifest seed={manifest and manifest.get('seed')}), requested "
                f"{corpus_size} seed={seed}. Refusing to overwrite silently: "
                "back up data/processed first, then re-run with --force. "
                f"Validation errors: {report['errors']}")
    try:
        from datasets import load_dataset
    except ImportError as e:
        raise ImportError("Install requirements.txt first: pip install datasets") from e
    # PubMedQA first (small, 1k rows). PDF names it pubmed_qa/pqa_labeled;
    # current HF id is qiaojin/PubMedQA. Try PDF name first, then canonical id.
    qa_ds, qa_name = None, None
    for name in ("pubmed_qa", "qiaojin/PubMedQA"):
        try:
            qa_ds = load_dataset(name, "pqa_labeled", split="train")
            qa_name = name; break
        except Exception:
            continue
    if qa_ds is None:
        raise RuntimeError("Could not load PubMedQA pqa_labeled from Hugging Face")
    qa = deduplicate((r for r in (normalize_pubmedqa(dict(x)) for x in qa_ds) if r),
                     key="pubid")
    # Abstracts: PDF names alexaapo/scientific_papers; fall back to scientific_papers.
    # Stream + shuffle buffer for reproducible sampling without multi-GB download.
    sp, sp_name = None, None
    for name in ("alexaapo/scientific_papers", "scientific_papers"):
        try:
            sp = load_dataset(name, "pubmed", split="train", streaming=streaming)
            sp_name = name; break
        except Exception:
            continue
    if sp is None:
        raise RuntimeError("Could not load scientific_papers/pubmed from Hugging Face")
    if streaming:
        sp = sp.shuffle(seed=seed, buffer_size=10_000)
    partial_path = processed / "articles.partial.jsonl"
    resumed = (list(read_jsonl(partial_path))
               if partial_path.exists() and not force else [])
    articles, counters = collect_articles(
        sp, corpus_size, existing=resumed,
        on_checkpoint=lambda recs: write_jsonl(recs, partial_path))
    report = validate_corpus(articles, expected_count=corpus_size, qa=qa)
    if not report["ok"]:
        raise RuntimeError(f"downloaded corpus failed validation: {report['errors']}")
    provenance = {
        "articles_dataset": sp_name, "articles_config": "pubmed",
        "articles_split": "train", "qa_dataset": qa_name,
        "qa_config": "pqa_labeled", "qa_split": "train",
        "corpus_size_requested": corpus_size, "article_count": len(articles),
        "qa_count": len(qa), "seed": seed, "streaming": streaming,
        "collection_counters": counters,
        "article_id_scheme": "sp_ + sha256(cleaned lowercased abstract)[:16] "
                             "(deterministic provenance hash, NOT a PubMed ID)",
        "missing_fields_note": "scientific_papers/pubmed has no title/pub_date/"
                               "PMID; those fields are null, never fabricated.",
        "generated_at_utc": datetime.now(timezone.utc).isoformat()}
    write_jsonl(articles, processed / "articles.jsonl")
    write_jsonl(qa, processed / "pubmedqa.jsonl")
    stats = dataset_stats(articles, qa)
    (processed / "dataset_stats.json").write_text(
        json.dumps(stats, indent=2), encoding="utf-8")
    (processed / "dataset_manifest.json").write_text(
        json.dumps(provenance, indent=2), encoding="utf-8")
    (processed / "validation_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")
    partial_path.unlink(missing_ok=True)
    stats.update({"reused_existing": False, "validation": report,
                  "provenance": provenance})
    return stats




