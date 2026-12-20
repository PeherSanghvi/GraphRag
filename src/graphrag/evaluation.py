"""Evaluation: Recall@5/10, MRR, ROUGE-L, BERTScore; 4-way comparison; resumable.

Gold standard: chunks of the gold article. Because scientific_papers/pubmed
has no PubMed ID/title/pub_date (see data.py), PubMedQA ID-filtering is
impossible as specified. A question is therefore matched to a corpus article
only by honest text evidence (exact token shingle + high token containment of
the PubMedQA context in the abstract), or by real PMID if a future corpus
provides one. Unmatched/ambiguous questions are reported with counts, never
silently mapped, padded, or given fabricated metrics. The real matched N is
reported even when it is below the ~200 target.

Configurations (same questions, same top_k, same generation settings):
  A fixed_vector    fixed chunks,    vector only
  B sentence_vector sentence chunks, vector only
  C semantic_vector semantic chunks, vector only
  D semantic_graph  semantic chunks, vector + entity graph expansion
Fairness note: strategies produce different chunk counts, so the Recall@k
denominator (gold chunks per article) differs by config; aggregate output
reports avg_gold_chunks per config so this is visible, not hidden.

Resumability: per-question JSONL checkpoint. Completed rows are skipped on
re-run (LLM calls never repeated), failed rows are recorded and retried,
corrupt checkpoint lines are counted and skipped, and rows whose settings
(top_k / generation / strategy / gold article) no longer match are re-run
and replaced. 'Not evaluated' is represented by None metrics, never 0.
"""
from __future__ import annotations
import csv, hashlib, json, os, re, time
from collections import defaultdict
from pathlib import Path
from statistics import mean

FAIRNESS_NOTE = (
    "Same questions/top_k/generation settings for every config. Chunk counts "
    "differ by strategy, so the Recall@k denominator (gold chunks for the "
    "gold article) differs by config; see avg_gold_chunks. Graph expansion "
    "(config D) is restricted to the config's strategy.")
_TOKEN = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    return _TOKEN.findall((text or "").lower())


def _dedupe_preserving_order(ids: list[str]) -> list[str]:
    seen, out = set(), []
    for i in ids:
        if i not in seen:
            seen.add(i)
            out.append(i)
    return out


def recall_at_k(retrieved_ids: list[str], gold_ids: set[str], k: int) -> float:
    """|retrieved[:k] ∩ gold| / |gold|, duplicates in retrieved counted once.
    Empty gold returns 0.0 for API compatibility; evaluate() guards that case
    as 'not evaluated' (None) instead of recording a fake zero."""
    if not isinstance(k, int) or isinstance(k, bool) or k < 1:
        raise ValueError("k must be a positive integer")
    if not gold_ids:
        return 0.0
    ranked = _dedupe_preserving_order(list(retrieved_ids))
    return len(set(ranked[:k]) & set(gold_ids)) / len(set(gold_ids))


def reciprocal_rank(retrieved_ids: list[str], gold_ids: set[str]) -> float:
    """1 / rank of the first gold chunk (duplicates removed first), else 0."""
    ranked = _dedupe_preserving_order(list(retrieved_ids))
    for i, cid in enumerate(ranked, start=1):
        if cid in gold_ids:
            return 1.0 / i
    return 0.0


def _lcs(a: list[str], b: list[str]) -> int:
    dp = [0] * (len(b) + 1)
    for x in a:
        prev = 0
        for j, y in enumerate(b, 1):
            cur = dp[j]
            dp[j] = prev + 1 if x == y else max(dp[j], dp[j - 1])
            prev = cur
    return dp[-1]


def rouge_backend() -> str:
    try:
        import rouge_score  # noqa: F401
        return "rouge_score (stemmer)"
    except ImportError:
        return "pure-python LCS fallback (no stemmer)"


def rouge_l(prediction: str, reference: str) -> float:
    """ROUGE-L F1. Uses rouge_score if installed, else equivalent pure-python
    LCS. The backend is recorded in evaluation rows (rouge_backend()) because
    stemming makes scores differ slightly between environments."""
    try:
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        return float(scorer.score(reference, prediction)["rougeL"].fmeasure)
    except ImportError:
        pass
    p, r = _tokens(prediction), _tokens(reference)
    if not p or not r:
        return 0.0
    lcs = _lcs(p, r)
    if lcs == 0:
        return 0.0
    prec, rec = lcs / len(p), lcs / len(r)
    return 2 * prec * rec / (prec + rec)


def bertscore_status() -> dict:
    try:
        import bert_score  # noqa: F401
        return {"available": True, "reason": None}
    except Exception as e:
        return {"available": False,
                "reason": f"bert_score not importable ({type(e).__name__}: {e}); "
                          "BERTScore reported as Not evaluated"}


def bertscore_f1(predictions: list[str],
                 references: list[str]) -> list[float] | None:
    """None when bert_score/torch/model is unavailable — reported as not
    evaluated, never faked and never crashing the evaluation run."""
    if len(predictions) != len(references):
        raise ValueError("predictions/references length mismatch")
    if not predictions:
        return None
    try:
        from bert_score import score as _score
        _, _, f1 = _score(predictions, references, lang="en", verbose=False)
        return [float(x) for x in f1]
    except Exception:
        return None


# --------------------------------------------------------------- text match
def _shingles(tokens: list[str], size: int = 10) -> set[tuple]:
    return {tuple(tokens[i:i + size]) for i in range(len(tokens) - size + 1)}


def _shingle_hash(shingle: tuple) -> int:
    return int.from_bytes(
        hashlib.blake2b(" ".join(shingle).encode(), digest_size=8).digest(),
        "little")


def match_questions(articles: list[dict], qa: list[dict], limit: int = 200,
                    min_containment: float = 0.85,
                    shingle_size: int = 10) -> tuple[list[dict], dict]:
    """Match PubMedQA questions to corpus articles by honest text evidence.

    A text match requires BOTH (a) an exact shared token shingle of
    `shingle_size` consecutive tokens between the PubMedQA context and the
    abstract, and (b) token containment |context ∩ abstract| / |context|
    >= min_containment. If two articles both qualify with near-equal
    containment the question is ambiguous and left unmatched. A real PMID
    match (article_id == pubid) is used when the corpus provides one.

    Returns (matched questions with gold_article_id/match_method/match_score,
    report with real counts: scanned, matched, unmatched, ambiguous,
    duplicates_skipped, target_limit). Stops scanning once `limit` matches
    are found; the report says exactly how far it scanned."""
    if limit < 1:
        raise ValueError("limit must be >= 1")
    by_id = {a["article_id"]: a for a in articles}
    # Hashed-shingle inverted index for candidate lookup (memory-light:
    # int hash -> article indices; exact shingles verified per candidate).
    abstract_tokens: dict[str, list[str]] = {}
    article_ids: list[str] = []
    shingle_index: dict[int, list[int]] = defaultdict(list)
    for idx, a in enumerate(articles):
        toks = _tokens(a.get("abstract") or "")
        abstract_tokens[a["article_id"]] = toks
        article_ids.append(a["article_id"])
        for h in {_shingle_hash(sh) for sh in _shingles(toks, shingle_size)}:
            shingle_index[h].append(idx)

    matched, seen_pubids = [], set()
    scanned = unmatched = ambiguous = duplicates = 0
    for q in qa:
        if len(matched) >= limit:
            break
        scanned += 1
        pubid = str(q.get("pubid"))
        if pubid in seen_pubids:
            duplicates += 1
            continue
        seen_pubids.add(pubid)
        if pubid in by_id:
            matched.append({**q, "gold_article_id": pubid,
                            "match_method": "pmid", "match_score": 1.0})
            continue
        ctx_tokens = _tokens(q.get("context") or "")
        if len(ctx_tokens) < 4:
            unmatched += 1
            continue
        if len(ctx_tokens) < shingle_size:
            # Short context: only an exact contiguous token sequence found in
            # exactly one article counts (generic phrases matching several
            # abstracts stay unmatched/ambiguous, never guessed).
            hits = [aid for aid, toks in abstract_tokens.items()
                    if any(toks[i:i + len(ctx_tokens)] == ctx_tokens
                           for i in range(len(toks) - len(ctx_tokens) + 1))]
            if len(hits) == 1:
                matched.append({**q, "gold_article_id": hits[0],
                                "match_method": "context_text_short",
                                "match_score": 1.0})
            elif len(hits) > 1:
                ambiguous += 1
            else:
                unmatched += 1
            continue
        ctx_shingles = _shingles(ctx_tokens, shingle_size)
        candidate_idx: set[int] = set()
        for sh in ctx_shingles:
            candidate_idx.update(shingle_index.get(_shingle_hash(sh), []))
        if not candidate_idx:
            unmatched += 1
            continue
        ctx_set = set(ctx_tokens)
        scored = []
        for idx in candidate_idx:
            aid = article_ids[idx]
            # Verify an exact shared shingle (hash was only for lookup).
            if not (ctx_shingles & _shingles(abstract_tokens[aid], shingle_size)):
                continue
            containment = len(ctx_set & set(abstract_tokens[aid])) / len(ctx_set)
            if containment >= min_containment:
                scored.append((containment, aid))
        if not scored:
            unmatched += 1
            continue
        scored.sort(reverse=True)
        if len(scored) > 1 and scored[0][0] - scored[1][0] < 0.02:
            ambiguous += 1
            continue
        matched.append({**q, "gold_article_id": scored[0][1],
                        "match_method": "context_text",
                        "match_score": round(scored[0][0], 4)})
    report = {"qa_total": len(qa), "qa_scanned": scanned,
              "matched": len(matched), "unmatched": unmatched,
              "ambiguous": ambiguous, "duplicates_skipped": duplicates,
              "target_limit": limit,
              "match_rate_scanned": round(len(matched) / scanned, 4) if scanned else None,
              "method": "PMID if present, else exact 10-token shingle + "
                        f"token containment >= {min_containment}; ambiguous "
                        "matches left unmatched. scientific_papers has no "
                        "PMID, so ID-filtering is impossible; real matched N "
                        "is reported, never padded to the target."}
    return matched, report


CONFIGS = [
    {"label": "A", "name": "fixed_vector", "strategy": "fixed", "expand_graph": False},
    {"label": "B", "name": "sentence_vector", "strategy": "sentence", "expand_graph": False},
    {"label": "C", "name": "semantic_vector", "strategy": "semantic", "expand_graph": False},
    {"label": "D", "name": "semantic_graph", "strategy": "semantic", "expand_graph": True},
]
_METRICS = ("recall@5", "recall@10", "mrr", "rouge_l", "bertscore_f1",
            "retrieval_latency_s", "generation_latency_s")


def _read_checkpoint(path: Path) -> tuple[dict[tuple[str, str], dict], int]:
    rows: dict[tuple[str, str], dict] = {}
    corrupt = 0
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                r = json.loads(line)
                rows[(r["config"], str(r["pubid"]))] = r  # last write wins
            except (json.JSONDecodeError, KeyError, TypeError):
                corrupt += 1
    return rows, corrupt


def _write_checkpoint(path: Path, rows: dict[tuple[str, str], dict]) -> None:
    """Atomic rewrite (temp file + replace) so BERTScore updates and retried
    failures are actually persisted in the per-question artifact."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        for key in sorted(rows):
            f.write(json.dumps(rows[key], ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def _row_compatible(row: dict, cfg: dict, q: dict, top_k: int,
                    generate_answers: bool, generation_top_k: int) -> bool:
    return (row.get("status") in ("completed", "not_evaluated")
            and row.get("strategy") == cfg["strategy"]
            and row.get("expand_graph") == cfg["expand_graph"]
            and row.get("top_k") == top_k
            and row.get("generate_answers") == generate_answers
            and row.get("generation_top_k") == generation_top_k
            and row.get("gold_article_id") == q["gold_article_id"]
            and row.get("question") == q["question"])


def evaluate(pipeline, questions: list[dict],
             gold_chunks_by_article: dict[str, dict[str, set[str]]],
             results_path: Path, configs=CONFIGS, top_k: int = 10,
             generate_answers: bool = True, generation_top_k: int = 5,
             compute_bertscore: bool = True, on_row=None) -> dict:
    """Run the config comparison, resumably.

    Per (config, question): retrieve top_k, compute Recall@5/10 + MRR
    against the gold article's chunks for that strategy, optionally generate
    from the top generation_top_k chunks and score ROUGE-L (reference answer
    is used only for scoring, never shown to the LLM). BERTScore is batched
    per config afterwards and persisted back into the checkpoint.
    A config whose gold chunks do not exist yet (e.g. semantic not ingested)
    yields status='not_evaluated' rows with None metrics — never zeros."""
    if top_k < 10:
        raise ValueError("top_k must be >= 10 so Recall@10 is meaningful")
    names = [c["name"] for c in configs]
    if len(set(names)) != len(names):
        raise ValueError("duplicate config names")
    results_path = Path(results_path)
    checkpoint, corrupt = _read_checkpoint(results_path)
    if corrupt:
        _write_checkpoint(results_path, checkpoint)  # drop corrupt lines
    preexisting_keys = set(checkpoint)

    def persist(key, row):
        checkpoint[key] = row
        if key in preexisting_keys:
            _write_checkpoint(results_path, checkpoint)
        else:
            results_path.parent.mkdir(parents=True, exist_ok=True)
            with results_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
            preexisting_keys.add(key)
        if on_row is not None:
            try:
                on_row(row)
            except Exception:
                pass  # partial-output writing must never kill evaluation
    wanted = {(c["name"], str(q["pubid"])) for c in configs for q in questions}
    resumed = retried = 0
    for cfg in configs:
        for q in questions:
            key = (cfg["name"], str(q["pubid"]))
            existing = checkpoint.get(key)
            if existing and _row_compatible(existing, cfg, q, top_k,
                                            generate_answers, generation_top_k):
                resumed += 1
                continue
            if existing:
                retried += 1
            gold = gold_chunks_by_article.get(q["gold_article_id"], {}) \
                .get(cfg["strategy"], set())
            row = {"config": cfg["name"], "label": cfg.get("label"),
                   "strategy": cfg["strategy"], "expand_graph": cfg["expand_graph"],
                   "pubid": str(q["pubid"]), "question": q["question"],
                   "gold_article_id": q["gold_article_id"],
                   "match_method": q.get("match_method"),
                   "match_score": q.get("match_score"),
                   "top_k": top_k, "generate_answers": generate_answers,
                   "generation_top_k": generation_top_k,
                   "gold_chunk_count": len(gold),
                   "retrieved": [], "recall@5": None, "recall@10": None,
                   "mrr": None, "retrieval_latency_s": None,
                   "generation_latency_s": None, "answer": None,
                   "rouge_l": None, "rouge_backend": rouge_backend(),
                   "bertscore_f1": None, "status": "failed", "error": None}
            if not gold:
                row["status"] = "not_evaluated"
                row["error"] = (f"no {cfg['strategy']} chunks for gold article "
                                f"{q['gold_article_id']} (strategy not built/"
                                "ingested yet); metrics Not evaluated")
                persist(key, row)
                continue
            try:
                start = time.perf_counter()
                chunks = pipeline.retrieve(q["question"], top_k=top_k,
                                           expand_graph=cfg["expand_graph"],
                                           strategy=cfg["strategy"])
                row["retrieval_latency_s"] = round(time.perf_counter() - start, 4)
                ids = [c.chunk_id for c in chunks]
                row["retrieved"] = ids
                row["recall@5"] = recall_at_k(ids, gold, 5)
                row["recall@10"] = recall_at_k(ids, gold, 10)
                row["mrr"] = reciprocal_rank(ids, gold)
                if generate_answers:
                    gen_start = time.perf_counter()
                    gen = pipeline.generate(q["question"],
                                            chunks[:generation_top_k])
                    row["generation_latency_s"] = round(
                        time.perf_counter() - gen_start, 4)
                    row["answer"] = gen["answer"]
                    row["grounded"] = gen.get("grounded")
                    if q.get("long_answer"):
                        row["rouge_l"] = rouge_l(gen["answer"], q["long_answer"])
                row["status"] = "completed"
            except Exception as e:
                # Retrieval metrics computed before a generation failure are
                # kept; the failure itself is recorded, never hidden.
                row["status"] = "failed"
                row["error"] = f"{type(e).__name__}: {e}"[:500]
            persist(key, row)

    bert_status = bertscore_status()
    if compute_bertscore and generate_answers:
        refs = {str(q["pubid"]): q.get("long_answer") or "" for q in questions}
        changed = False
        for cfg in configs:
            pending = [checkpoint[k] for k in sorted(wanted)
                       if k[0] == cfg["name"]
                       and checkpoint[k].get("status") == "completed"
                       and checkpoint[k].get("answer")
                       and checkpoint[k].get("bertscore_f1") is None
                       and refs.get(k[1])]
            if pending:
                scores = bertscore_f1([r["answer"] for r in pending],
                                      [refs[r["pubid"]] for r in pending])
                if scores is not None:
                    for r, s in zip(pending, scores):
                        r["bertscore_f1"] = s
                    changed = True
                else:
                    bert_status = {"available": False,
                                   "reason": "BERTScore computation failed or "
                                             "model unavailable; reported as "
                                             "Not evaluated"}
        if changed:
            _write_checkpoint(results_path, checkpoint)

    rows = [checkpoint[k] for k in sorted(wanted) if k in checkpoint]
    return {"per_question": rows,
            "aggregate": aggregate(rows, configs=configs),
            "metadata": {"questions": len(questions), "top_k": top_k,
                         "generation_top_k": generation_top_k,
                         "generate_answers": generate_answers,
                         "configs": [dict(c) for c in configs],
                         "resumed_rows": resumed, "retried_rows": retried,
                         "corrupt_checkpoint_lines": corrupt,
                         "rouge_backend": rouge_backend(),
                         "bertscore": bert_status,
                         "fairness_note": FAIRNESS_NOTE}}


def aggregate(rows: list[dict], configs=None) -> dict:
    """Per-config means over evaluated rows only. Every requested config is
    present even with zero evaluated rows (metrics None = Not evaluated),
    with explicit denominators per metric."""
    names = [c["name"] for c in configs] if configs else \
        sorted({r["config"] for r in rows})
    out = {}
    for name in names:
        sub = [r for r in rows if r["config"] == name]
        # Rows without a status field are legacy completed rows.
        evaluated = [r for r in sub if r.get("status") in (None, "completed")]
        gold_counts = [r["gold_chunk_count"] for r in sub
                       if r.get("gold_chunk_count") is not None]
        entry: dict = {"n": len(sub), "n_evaluated": len(evaluated),
                       "n_failed": sum(1 for r in sub if r.get("status") == "failed"),
                       "n_not_evaluated": sum(
                           1 for r in sub if r.get("status") == "not_evaluated"),
                       "avg_gold_chunks": (round(mean(gold_counts), 2)
                                           if gold_counts else None),
                       "metric_counts": {}}
        for metric in _METRICS:
            vals = [r[metric] for r in evaluated if r.get(metric) is not None]
            entry[metric] = round(mean(vals), 4) if vals else None
            entry["metric_counts"][metric] = len(vals)
        entry["status"] = "evaluated" if evaluated else "not_evaluated"
        out[name] = entry
    return out


def write_evaluation_outputs(result: dict, out_dir: Path) -> dict:
    """Downloadable artifacts: aggregate JSON, per-question JSONL + CSV,
    summary JSON (aggregate + metadata). Returns {name: path}."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = {}
    agg_path = out_dir / "evaluation_aggregate.json"
    agg_path.write_text(json.dumps(result["aggregate"], indent=2),
                        encoding="utf-8")
    paths["aggregate_json"] = agg_path
    summary_path = out_dir / "evaluation_summary.json"
    summary_path.write_text(json.dumps(
        {"aggregate": result["aggregate"], "metadata": result.get("metadata")},
        indent=2), encoding="utf-8")
    paths["summary_json"] = summary_path
    jsonl_path = out_dir / "evaluation_per_question.jsonl"
    with jsonl_path.open("w", encoding="utf-8") as f:
        for r in result["per_question"]:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    paths["per_question_jsonl"] = jsonl_path
    csv_path = out_dir / "evaluation_per_question.csv"
    fields = ["config", "label", "strategy", "expand_graph", "pubid",
              "question", "gold_article_id", "match_method", "match_score",
              "gold_chunk_count", "retrieved", "recall@5", "recall@10", "mrr",
              "rouge_l", "bertscore_f1", "retrieval_latency_s",
              "generation_latency_s", "status", "error", "answer"]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for r in result["per_question"]:
            row = dict(r)
            row["retrieved"] = ";".join(r.get("retrieved") or [])
            writer.writerow(row)
    paths["per_question_csv"] = csv_path
    return paths


def manual_comparison(pipeline, questions: list[dict], strategy: str | None = "semantic",
                      top_k: int = 5,
                      checkpoint_path: Path | None = None) -> list[dict]:
    """PDF Phase 3: same questions with vs without graph expansion.

    The reference long_answer is stored for manual comparison and ROUGE-L
    scoring only — it is never passed to the LLM. Resumable when
    checkpoint_path is given (completed pubids skipped, failures recorded
    and retried). strategy='semantic' is the spec default; pass 'fixed' or
    'sentence' for an interim run before semantic ingestion, or None for all
    strategies mixed (labelled as such in each row)."""
    done: dict[str, dict] = {}
    if checkpoint_path is not None and Path(checkpoint_path).exists():
        for line in Path(checkpoint_path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                try:
                    r = json.loads(line)
                    if r.get("status") == "completed" and r.get("strategy") == strategy:
                        done[str(r["pubid"])] = r
                except (json.JSONDecodeError, KeyError):
                    continue
    rows = []
    for q in questions:
        pubid = str(q["pubid"])
        if pubid in done:
            rows.append(done[pubid])
            continue
        row = {"pubid": pubid, "question": q["question"],
               "long_answer": q.get("long_answer"),
               "gold_article_id": q.get("gold_article_id"),
               "match_method": q.get("match_method"),
               "match_score": q.get("match_score"),
               "strategy": strategy, "top_k": top_k, "status": "completed",
               "error": None}
        try:
            for label, expand in [("without_graph", False), ("with_graph", True)]:
                res = pipeline.answer(q["question"], top_k=top_k,
                                      expand_graph=expand, strategy=strategy)
                row[label] = {
                    "answer": res["answer"],
                    "sources": [s["chunk_id"] for s in res["sources"]],
                    "grounded": res.get("grounded"),
                    "retrieval_latency_s": res.get("retrieval_latency_s"),
                    "generation_latency_s": res.get("generation_latency_s"),
                    "rouge_l": (rouge_l(res["answer"], q["long_answer"])
                                if q.get("long_answer") else None)}
        except Exception as e:
            row["status"] = "failed"
            row["error"] = f"{type(e).__name__}: {e}"[:500]
        rows.append(row)
        if checkpoint_path is not None:
            Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
            with Path(checkpoint_path).open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
    return rows




