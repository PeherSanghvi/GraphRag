# Remaining Limitations + Exact Local Commands (19 Dec 2026)

## BLOCKED / NOT_VERIFIED (only possible on peher's machine)
Semantic ingestion; SEMANTIC_SIMILAR creation; live graph integrity; manual-10;
full A-D evaluation + real matched N; BERTScore live; GDS live Cypher;
screenshots/AppTest; 5,000-vs-6,000 corpus decision + possible rebuild;
dataset-alternative decision; entity-filter effect on 87,243 entities.
Project is therefore NOT marked complete.

## Paste-ready commands (repo root, venv active)
Windows PowerShell activate: `.venv\Scripts\Activate.ps1`
cmd: `.venv\Scripts\activate.bat` · POSIX: `source .venv/bin/activate`

```powershell
git pull
docker compose up -d
python scripts/check_environment.py
# Which 6,000 cause? (backup first)
Copy-Item data\processed data\processed_backup_2026-12-19 -Recurse
Copy-Item data\chunks data\chunks_backup_2026-12-19 -Recurse
(Get-Content data\processed\articles.jsonl).Count
python scripts/download_data.py --validate-only
python scripts/ingest_graph.py --validate-only
# Semantic ingestion (idempotent), then similar edges (long O(n^2) pass)
python scripts/ingest_graph.py --strategies semantic --skip-similar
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
