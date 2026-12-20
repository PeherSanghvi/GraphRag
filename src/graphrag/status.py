"""First-run setup status + plain-language page guide.

Pure logic (no Streamlit/Neo4j imports) so the empty-state behaviour is
unit-testable. The UI uses this to explain *why* a page is empty and the
exact next command, instead of looking broken.
"""
from __future__ import annotations

DOWNLOAD_COMMAND = "python scripts/download_data.py --corpus-size 5000"
CHUNK_COMMAND = "python scripts/build_chunks.py"
# Fast path: fixed+sentence chunks are built first; semantic can follow later.
INGEST_COMMAND = ("python scripts/ingest_graph.py "
                  "--strategies fixed sentence --skip-similar")
INGEST_SEMANTIC_COMMAND = "python scripts/ingest_graph.py --strategies semantic"
EVALUATION_COMMAND = ("python scripts/run_evaluation.py "
                      "--limit 200 --generate-limit 25")
DOCKER_COMMAND = "docker compose up -d"
APP_COMMAND = "streamlit run app.py"

PAGE_GUIDE = {
    "Research Assistant": (
        "Ask a biomedical question here. The app searches the research "
        "papers, follows graph connections, and answers with citations."),
    "Knowledge Graph": (
        "See the graph itself: papers, text chunks and medical entities "
        "connected together. Search an entity (e.g. diabetes) to explore."),
    "Semantic Chunking": (
        "Compare the 3 ways abstracts are split into chunks: fixed, "
        "sentence and semantic, with the t-SNE cluster plot."),
    "Model Evaluation": (
        "Quality scores (Recall@5/10, MRR, ROUGE-L, BERTScore) from the "
        "PubMedQA-context evaluation. Scores are never made up."),
}

HOW_TO_USE = [
    ("1. Start Neo4j", f"{DOCKER_COMMAND}  (sidebar footer shows connection status)"),
    ("2. Download papers", DOWNLOAD_COMMAND),
    ("3. Build chunks", CHUNK_COMMAND),
    ("4. Ingest into the graph", INGEST_COMMAND),
    ("5. Ask questions", "Open Research Assistant and ask — answers cite the chunks used."),
    ("6. Later, when ready",
     f"Semantic chunks: {INGEST_SEMANTIC_COMMAND} · Evaluation: {EVALUATION_COMMAND}"),
]


def setup_status(article_count: int, stats: dict | None) -> dict:
    """Describe pipeline readiness from local article count + Neo4j stats.

    stats=None means Neo4j could not be reached. Returns stage/ready/title/
    message/next_command; the UI renders these verbatim.
    """
    if not article_count:
        return {"stage": "no_articles", "ready": False,
                "title": "Step 1 pending: no papers downloaded yet",
                "message": ("The corpus is empty because the dataset "
                            "has not been downloaded on this machine yet. "
                            "Nothing is broken — run the download, then build "
                            "chunks and ingest them."),
                "next_command": DOWNLOAD_COMMAND}
    if stats is None:
        return {"stage": "neo4j_unreachable", "ready": False,
                "title": "Neo4j is not reachable",
                "message": (f"{article_count:,} abstracts are downloaded, but the "
                            "app cannot connect to Neo4j, so the graph pages and "
                            "answers cannot work yet. Start Neo4j, then refresh."),
                "next_command": DOCKER_COMMAND}
    chunks = int(stats.get("chunks") or 0)
    entities = int(stats.get("entities") or 0)
    relationships = int(stats.get("relationships") or 0)
    graph_articles = stats.get("articles")
    if graph_articles is not None and int(graph_articles) > 0 \
            and int(graph_articles) != article_count:
        # Counts shown are real DB counts, but the graph was built from a
        # different corpus (e.g. pre-repair 6,000 vs repaired 5,000) — say
        # so instead of presenting stale counts as current (2026-12-19).
        return {"stage": "corpus_graph_mismatch", "ready": False,
                "title": "Graph was built from a different corpus — rebuild needed",
                "message": (f"The downloaded corpus has {article_count:,} "
                            f"abstracts, but Neo4j contains "
                            f"{int(graph_articles):,} articles, {chunks:,} "
                            f"chunks, {entities:,} entities and "
                            f"{relationships:,} relationships. Those counts "
                            "are the real database counts, but they are stale "
                            "for the current corpus. Rebuild chunks, reset "
                            "the graph (after a Neo4j backup) and re-ingest, "
                            "then refresh this page."),
                "next_command": CHUNK_COMMAND}
    if chunks == 0:
        return {"stage": "ingestion_pending", "ready": False,
                "title": "Papers are loaded — graph ingestion has not run yet",
                "message": (f"{article_count:,} abstracts are downloaded and Neo4j "
                            "is connected, but Chunks / Entities / Relationships "
                            "are 0 because ingestion has not run on this machine. "
                            "That is why the Knowledge Graph is empty and answers "
                            "say 'insufficient evidence'. Run ingestion (fixed + "
                            "sentence first for speed; semantic can be ingested "
                            "later), then refresh this page."),
                "next_command": INGEST_COMMAND}
    if entities == 0 or relationships == 0:
        return {"stage": "ingestion_partial", "ready": False,
                "title": "Ingestion is only partly done",
                "message": (f"{chunks:,} chunks are in Neo4j, but entities="
                            f"{entities:,} and relationships={relationships:,}. "
                            "Re-run ingestion so entities and relationships are "
                            "created, then refresh."),
                "next_command": INGEST_COMMAND}
    return {"stage": "ready", "ready": True,
            "title": "Graph is ready",
            "message": (f"{chunks:,} chunks, {entities:,} entities and "
                        f"{relationships:,} relationships are in Neo4j. "
                        "Research Assistant and Knowledge Graph should work now."),
            "next_command": None}

# --- Pure UI formatting / derivation helpers (audit additions) -------------
# Kept here (no Streamlit import) so every number/label the UI shows is
# unit-testable and derived only from real backend/result data.
import csv as _csv
import io as _io

NOT_EVALUATED = "Not evaluated"
EVAL_METRICS = [("Recall@5", "recall@5"), ("Recall@10", "recall@10"),
                ("MRR", "mrr"), ("ROUGE-L", "rouge_l"),
                ("BERTScore F1", "bertscore_f1")]
# metric key -> True if higher is better (latency: lower is better)
METRIC_HIGHER_BETTER = {"recall@5": True, "recall@10": True, "mrr": True,
                        "rouge_l": True, "bertscore_f1": True,
                        "retrieval_latency_s": False, "generation_latency_s": False}

def fmt_count(value) -> str:
    """12345 -> '12,345'; missing -> em dash (never a fabricated 0)."""
    if value is None or value == "":
        return "—"
    try:
        return f"{int(value):,}"
    except (TypeError, ValueError):
        return str(value)

def fmt_score(value, digits: int = 4) -> str:
    if value is None:
        return NOT_EVALUATED
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return NOT_EVALUATED

def fmt_seconds(value) -> str:
    if value is None:
        return "—"
    try:
        return f"{float(value):.2f}s"
    except (TypeError, ValueError):
        return "—"

def evidence_origin(chunk: dict) -> str:
    """Vector hit vs graph-expanded, from backend graph_distance/score."""
    dist = chunk.get("graph_distance") or 0
    if chunk.get("source") == "similar" or int(dist or 0) == 1:
        return "Graph-expanded (semantic-similar edge)"
    if dist and int(dist) > 0:
        shared = chunk.get("shared_entities") or 0
        return f"Graph-expanded (distance {dist}, {shared} shared entit" \
               f"{'y' if shared == 1 else 'ies'})"
    return "Vector search hit"

def truncate(text: str, limit: int = 280) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[:limit].rstrip() + "…"

def filter_articles(articles: list[dict], query: str) -> list[dict]:
    q = (query or "").strip().lower()
    if not q:
        return list(articles)
    return [a for a in articles if q in " ".join(
        str(a.get(k) or "") for k in ("article_id", "title", "abstract")).lower()]

def paginate(items: list, page: int, per_page: int) -> tuple[list, int, int]:
    """Returns (page_items, clamped_page, total_pages)."""
    per_page = max(1, int(per_page))
    total_pages = max(1, (len(items) + per_page - 1) // per_page)
    page = min(max(0, int(page)), total_pages - 1)
    return items[page * per_page:(page + 1) * per_page], page, total_pages

def article_metadata(article: dict) -> dict:
    """Honest metadata labels; missing source fields are said to be missing.
    No PubMed link is ever constructed from a synthetic article_id."""
    pubmed_id = article.get("pubmed_id") or article.get("pmid")
    return {
        "title": article.get("title") or "Title not provided by source dataset",
        "pub_date": article.get("pub_date") or "Publication date not provided by source dataset",
        "source": article.get("source") or "Source not recorded",
        "sections": article.get("section_names") or "Section names not provided",
        "pubmed_url": (f"https://pubmed.ncbi.nlm.nih.gov/{pubmed_id}/"
                       if pubmed_id else None),
    }

def chunk_summary(chunks: list[dict]) -> dict:
    """Totals from real chunk dicts (whitespace token count, as chunker)."""
    lens = [len(str(c.get("text") or "").split()) for c in chunks]
    return {"chunk_count": len(chunks), "total_tokens": sum(lens),
            "avg_tokens": round(sum(lens) / len(lens), 2) if lens else 0,
            "min_tokens": min(lens) if lens else 0,
            "max_tokens": max(lens) if lens else 0}

def eval_configs(aggregate) -> dict:
    """Only dict-valued entries are configurations (tolerates metadata keys)."""
    if not isinstance(aggregate, dict):
        return {}
    return {k: v for k, v in aggregate.items() if isinstance(v, dict)}

def dedupe_eval_rows(rows: list[dict]) -> list[dict]:
    """Last row wins per (config, pubid) — checkpoint appends/retries."""
    seen: dict = {}
    unkeyed = []
    for row in rows or []:
        if row.get("config") and row.get("pubid") is not None:
            seen[(row["config"], str(row["pubid"]))] = row
        elif row.get("config"):
            unkeyed.append(row)  # legacy rows without pubid: keep as-is
    return unkeyed + list(seen.values())


def aggregate_from_rows(rows: list[dict]) -> dict:
    """Aggregate real per-question rows (same means as evaluation.aggregate)."""
    rows = dedupe_eval_rows(rows)
    out = {}
    for cfg in sorted({r.get("config") for r in rows if r.get("config")}):
        sub = [r for r in rows if r.get("config") == cfg]
        evaluated = [r for r in sub
                     if r.get("status") in (None, "completed")]
        entry = {"n": len(sub), "n_evaluated": len(evaluated),
                 "n_generate": sum(1 for r in sub if r.get("answer")),
                 "metric_counts": {}}
        for key in ("recall@5", "recall@10", "mrr", "rouge_l",
                    "bertscore_f1", "retrieval_latency_s",
                    "generation_latency_s"):
            vals = [r[key] for r in evaluated
                    if isinstance(r.get(key), (int, float))]
            entry[key] = round(sum(vals) / len(vals), 4) if vals else None
            entry["metric_counts"][key] = len(vals)
        out[cfg] = entry
    return out


def merge_partial_evaluation(retrieval_rows: list[dict],
                             generation_rows: list[dict]):
    """Real partial scores from the two evaluation checkpoints.

    Root cause of the empty Model Evaluation page (2026-12-20): the final
    aggregate/per-question files are written only when the whole run ends,
    while progress lives in evaluation_retrieval_checkpoint.jsonl and
    evaluation_generation_checkpoint.jsonl, which the UI never read — so a
    long/interrupted/resumed run showed "Not evaluated yet" despite real
    completed work. Retrieval metrics come from the retrieval checkpoint
    (large N), ROUGE-L/BERTScore F1 from completed generations only;
    pending metrics stay None (Not evaluated), never 0 or padded.
    Returns (configs, display_rows, progress)."""
    retrieval_rows = dedupe_eval_rows(retrieval_rows)
    generation_rows = dedupe_eval_rows(generation_rows)
    if not retrieval_rows and not generation_rows:
        return {}, [], {}
    configs = aggregate_from_rows(retrieval_rows or generation_rows)
    gen_agg = aggregate_from_rows(generation_rows)
    for name, gen in gen_agg.items():
        entry = configs.setdefault(name, {"n": gen["n"],
                                          "n_evaluated": gen["n_evaluated"],
                                          "metric_counts": {}})
        for key in ("rouge_l", "bertscore_f1", "generation_latency_s"):
            entry[key] = gen.get(key)
            entry.setdefault("metric_counts", {})[key] = \
                gen["metric_counts"].get(key, 0)
        entry["n_generate"] = gen["n"]
        entry["n_generate_evaluated"] = gen["n_evaluated"]
    for entry in configs.values():
        entry.setdefault("n_generate", 0)
        entry.setdefault("n_generate_evaluated", 0)
    progress = {
        "retrieval_rows": len(retrieval_rows),
        "generation_rows": len(generation_rows),
        "retrieval_per_config": {name: v["n"]
                                 for name, v in configs.items()},
        "generation_per_config": {name: v["n_generate"]
                                  for name, v in configs.items()},
        "bertscore_scored": sum(
            1 for r in generation_rows
            if isinstance(r.get("bertscore_f1"), (int, float))),
    }
    # Per-question table: generation rows carry answers + all metrics;
    # fall back to retrieval rows while generation has not started.
    return configs, (generation_rows or retrieval_rows), progress

def eval_row_status(rows: list[dict]) -> dict:
    """Counts of incomplete rows; a missing answer/metric is not a 0 score."""
    return {"total": len(rows),
            "no_answer": sum(1 for r in rows if not r.get("answer")),
            "missing_rouge_l": sum(1 for r in rows if r.get("rouge_l") is None),
            "missing_bertscore": sum(1 for r in rows
                                      if r.get("bertscore_f1") is None),
            "no_retrieved": sum(1 for r in rows if not r.get("retrieved"))}

def comparison_rows(traditional: dict | None, graphrag: dict | None) -> list[dict]:
    """Absolute + % differences from real aggregate dicts only."""
    rows = []
    for key, higher in METRIC_HIGHER_BETTER.items():
        trad = (traditional or {}).get(key)
        graph = (graphrag or {}).get(key)
        if not isinstance(trad, (int, float)) or not isinstance(graph, (int, float)):
            rows.append({"metric": key, "traditional_rag": trad, "graphrag": graph,
                         "abs_diff": None, "pct_diff": None, "verdict": "unavailable"})
            continue
        diff = round(graph - trad, 4)
        pct = round(100.0 * diff / trad, 2) if trad != 0 else None
        if diff == 0:
            verdict = "no difference"
        elif (diff > 0) == higher:
            verdict = "improvement"
        else:
            verdict = "regression"
        rows.append({"metric": key, "traditional_rag": trad, "graphrag": graph,
                     "abs_diff": diff, "pct_diff": pct, "verdict": verdict})
    return rows

def rows_to_csv(rows: list[dict]) -> str:
    if not rows:
        return ""
    fields: list[str] = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    buf = _io.StringIO()
    writer = _csv.DictWriter(buf, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for r in rows:
        writer.writerow({k: (", ".join(map(str, v)) if isinstance(v, list) else v)
                         for k, v in r.items()})
    return buf.getvalue()




