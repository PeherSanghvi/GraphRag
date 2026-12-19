# Evaluation Results (19 Dec 2026)

**Not evaluated.** No Recall@5/10, MRR, ROUGE-L or BERTScore values exist yet;
none are claimed. UI shows "Not evaluated", never zeros.

Pipeline repaired and code-verified: honest text-match (real N reported,
ambiguous unmatched, never padded to ~200), configs A fixed+vector /
B sentence+vector / C semantic+vector / D semantic+GraphRAG with fairness
note, resumable per-question checkpoint (failures recorded/retried, corrupt
lines cleaned, settings compatibility), missing strategy = not_evaluated with
None metrics, BERTScore persisted or None+reason, CSV/JSONL/summary outputs.
Metrics hand-verified: Recall@5=1/3, Recall@10=2/3, MRR=1/2 (with duplicates),
ROUGE-L=6/7.

Run locally (resumable): `python scripts/run_evaluation.py --limit 200 --no-generate`
then `python scripts/run_evaluation.py --limit 200`.
