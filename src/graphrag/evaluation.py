"""Evaluation: Recall@5/10, MRR, ROUGE-L, BERTScore; 4-way comparison; resumable.

Gold standard: chunks of the gold article. Because scientific_papers has no PMID
(see data.py), a PubMedQA question is 'matched' when its context text is found in a
corpus abstract, OR when the corpus was built with real PMIDs (article_id == pubid).
Unmatched questions are reported, never silently mapped.
"""
from __future__ import annotations
import json, re, time
from pathlib import Path
from statistics import mean

def recall_at_k(retrieved_ids: list[str], gold_ids: set[str], k: int) -> float:
    if not gold_ids:
        return 0.0
    return len(set(retrieved_ids[:k]) & gold_ids) / len(gold_ids)

def reciprocal_rank(retrieved_ids: list[str], gold_ids: set[str]) -> float:
    for i, cid in enumerate(retrieved_ids, start=1):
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

def rouge_l(prediction: str, reference: str) -> float:
    """ROUGE-L F1. Uses rouge_score if installed, else equivalent pure-python LCS."""
    try:
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        return float(scorer.score(reference, prediction)["rougeL"].fmeasure)
    except ImportError:
        pass
    tok = lambda s: re.findall(r"[a-z0-9]+", s.lower())
    p, r = tok(prediction), tok(reference)
    if not p or not r:
        return 0.0
    lcs = _lcs(p, r)
    if lcs == 0:
        return 0.0
    prec, rec = lcs / len(p), lcs / len(r)
    return 2 * prec * rec / (prec + rec)

def bertscore_f1(predictions: list[str], references: list[str]) -> list[float] | None:
    """None when bert_score/torch unavailable — reported as not evaluated, not faked."""
    try:
        from bert_score import score as _score
    except ImportError:
        return None
    _, _, f1 = _score(predictions, references, lang="en", verbose=False)
    return [float(x) for x in f1]

def match_questions(articles: list[dict], qa: list[dict], limit: int = 200) -> tuple[list[dict], dict]:
    by_id = {a["article_id"]: a for a in articles}
    matched, unmatched = [], 0
    for q in qa:
        gold = None
        if q["pubid"] in by_id:
            gold = by_id[q["pubid"]]
        elif q.get("context"):
            probe = q["context"][:200].lower()
            gold = next((a for a in articles if probe in a["abstract"].lower()), None)
        if gold:
            matched.append({**q, "gold_article_id": gold["article_id"]})
            if len(matched) >= limit:
                break
        else:
            unmatched += 1
    return matched, {"qa_total": len(qa), "matched": len(matched), "unmatched_seen": unmatched}

CONFIGS = [
    {"name": "fixed_vector", "strategy": "fixed", "expand_graph": False},
    {"name": "sentence_vector", "strategy": "sentence", "expand_graph": False},
    {"name": "semantic_vector", "strategy": "semantic", "expand_graph": False},
    {"name": "semantic_graph", "strategy": "semantic", "expand_graph": True},
]

def evaluate(pipeline, questions: list[dict], gold_chunks_by_article: dict[str, dict[str, set[str]]],
             results_path: Path, configs=CONFIGS, top_k: int = 10,
             generate_answers: bool = True) -> dict:
    """Resumable: completed (config, pubid) rows in results_path JSONL are skipped,
    so LLM calls are never repeated. gold_chunks_by_article[article_id][strategy]."""
    done: dict[tuple[str, str], dict] = {}
    if results_path.exists():
        for line in results_path.read_text().splitlines():
            if line.strip():
                r = json.loads(line); done[(r["config"], r["pubid"])] = r
    results_path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(done.values())
    with results_path.open("a", encoding="utf-8") as out:
        for cfg in configs:
            for q in questions:
                if (cfg["name"], q["pubid"]) in done:
                    continue
                gold = gold_chunks_by_article.get(q["gold_article_id"], {}).get(cfg["strategy"], set())
                start = time.perf_counter()
                chunks = pipeline.retrieve(q["question"], top_k=top_k,
                                           expand_graph=cfg["expand_graph"],
                                           strategy=cfg["strategy"])
                latency = time.perf_counter() - start
                ids = [c.chunk_id for c in chunks]
                row = {"config": cfg["name"], "pubid": q["pubid"], "question": q["question"],
                       "gold_article_id": q["gold_article_id"], "retrieved": ids,
                       "recall@5": recall_at_k(ids, gold, 5),
                       "recall@10": recall_at_k(ids, gold, 10),
                       "mrr": reciprocal_rank(ids, gold),
                       "retrieval_latency_s": round(latency, 4),
                       "answer": None, "rouge_l": None, "bertscore_f1": None}
                if generate_answers:
                    gen = pipeline.generate(q["question"], chunks[:5])
                    row["answer"] = gen["answer"]
                    row["rouge_l"] = rouge_l(gen["answer"], q["long_answer"])
                out.write(json.dumps(row) + "\n"); out.flush()
                rows.append(row)
    # BERTScore in one batch per config (only rows missing it, with answers)
    refs = {q["pubid"]: q["long_answer"] for q in questions}
    for cfg in configs:
        pending = [r for r in rows if r["config"] == cfg["name"] and r.get("answer")
                   and r.get("bertscore_f1") is None]
        if pending:
            scores = bertscore_f1([r["answer"] for r in pending],
                                  [refs[r["pubid"]] for r in pending])
            if scores:
                for r, s in zip(pending, scores):
                    r["bertscore_f1"] = s
    return {"per_question": rows, "aggregate": aggregate(rows)}

def aggregate(rows: list[dict]) -> dict:
    out = {}
    for cfg in sorted({r["config"] for r in rows}):
        sub = [r for r in rows if r["config"] == cfg]
        def avg(key):
            vals = [r[key] for r in sub if r.get(key) is not None]
            return round(mean(vals), 4) if vals else None
        out[cfg] = {"n": len(sub), "recall@5": avg("recall@5"), "recall@10": avg("recall@10"),
                    "mrr": avg("mrr"), "rouge_l": avg("rouge_l"),
                    "bertscore_f1": avg("bertscore_f1"),
                    "retrieval_latency_s": avg("retrieval_latency_s")}
    return out
