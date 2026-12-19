# Remaining Limitations + Exact Local Commands (19 Dec 2026)

## BLOCKED / NOT_VERIFIED (only possible on peher's machine)
5,000-corpus rebuild (peher approved 19 Dec 2026; root cause verified:
5,000 scientific_papers/pubmed + 1,000 locally merged pubmedqa/context in
articles.jsonl; live repair DONE 19 Dec 2026 — corpus exactly 5,000,
validation ok; rebuild blocked at build_chunks semantic step by
<=2-sentence over-limit bug, fixed code-side, resume pending); semantic
ingestion; SEMANTIC_SIMILAR creation; live graph integrity; manual-10;
full A-D evaluation + real matched N; BERTScore live; GDS live Cypher;
screenshots/AppTest; dataset-alternative decision; entity-filter effect
on the old 87,243 entities (graph will be rebuilt).
Project is therefore NOT marked complete.

## Paste-ready commands (repo root, venv active)
Windows PowerShell activate: `.venv\Scripts\Activate.ps1`
cmd: `.venv\Scripts\activate.bat` · POSIX: `source .venv/bin/activate`

```powershell
git pull
docker compose up -d
python scripts/check_environment.py
# Backups already exist (processed_backup_2026-12-19 / chunks_backup_2026-12-19);
# repair also makes its own timestamped backup before changing anything.
# 1) Repair corpus to exactly 5,000 (dry-run first, then apply)
python scripts/repair_corpus.py
python scripts/repair_corpus.py --apply
python scripts/download_data.py --validate-only
# 2) Rebuild ALL chunk strategies from the repaired corpus
python scripts/build_chunks.py
# 3) Back up/export Neo4j first (neo4j-admin database dump or volume copy),
#    then reset the stale 6,000-article graph data (explicit confirmation)
python scripts/ingest_graph.py --reset-graph --confirm-reset-graph
# 4) Re-ingest all strategies, then similar edges (long O(n^2) pass)
python scripts/ingest_graph.py --strategies fixed sentence semantic --skip-similar
python scripts/ingest_graph.py --validate-only
python scripts/ingest_graph.py --strategies semantic --replace-similar
python scripts/ingest_graph.py --validate-only
# Evaluation (resumable; real matched N printed, may be < 200)
python scripts/run_evaluation.py --manual-10
python scripts/run_evaluation.py --limit 200 --no-generate
python scripts/run_evaluation.py --limit 200
python -m pytest -q
streamlit run app.py
```
POSIX equivalents: `cp -r data/processed data/processed_backup_2026-12-19`,
`wc -l data/processed/articles.jsonl`; other commands identical with `/`.

Neo4j Browser cross-checks:
```cypher
MATCH (c:Chunk) RETURN c.strategy, count(c);
MATCH ()-[r]->() RETURN type(r), count(r);
MATCH (c:Chunk) WHERE NOT (:Article)-[:HAS_CHUNK]->(c) RETURN count(c) AS orphan_chunks;
SHOW VECTOR INDEXES YIELD name, state, options RETURN name, state, options;
RETURN apoc.version() AS apoc, gds.version() AS gds;
```
Ollama: model in local `.env` must be exactly `llama3.2:3b-fast`
(`ollama list` to confirm). Never commit `.env`; rotate the Neo4j password
that was exposed in the public repo when peher approves removal.
