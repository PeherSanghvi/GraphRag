# UI Validation Report (19 Dec 2026)

7 pages preserved, palette preserved exactly. Audit fixes per page are listed
in QA_AUDIT_CHECKLIST.md rows 28-35 (escaping, caches, controls passed to
backend, session-state comparison/history, bounded graph with legend/details/
search, library pagination/entities, live chunking comparison + guarded
t-SNE/UMAP, evaluation/comparison from real files only, configuration with
actual connectivity checks + reset, no credentials rendered).

Screenshots: NOT_VERIFIED — Streamlit/Neo4j/Ollama absent in audit VM, nothing
faked. AppTest all-pages test included (tests/test_audit_ui.py; 13 passed,
4 env-skipped in VM) and will execute where Streamlit exists. Capture locally:
git pull; streamlit run app.py; open http://localhost:8501; screenshot all 7
pages + a cited answer + Knowledge Graph legend into screenshots/.

## Live follow-up (19 Dec 2026)
Peher's screenshot: sidebar inactive nav white/invisible, active red
(Streamlit button styles overriding theme CSS). Fixed with !important +
stBaseButton selectors (inactive #16263F/#E6EEF7, active accent #087F79,
focus outline #55D6BE) + CSS regression test. Same screenshot showed
Abstracts 5,000 with graph counts 0 while Neo4j still held the stale
6,000-article graph: stats() returns real DB counts (no corpus filter);
setup_status now has a corpus_graph_mismatch stage naming both counts
instead of presenting stale counts as current. Visual re-verification
NOT_VERIFIED until she refreshes locally.

## Update 2026-12-19 (nested-expander crash + sidebar polish)
Live screenshot: session-history expander contained evidence-card expanders
(StreamlitAPIException). Fixed via `evidence_cards(..., nested=True)`
bordered-card mode; AST regression test audits all of app.py for nested
expanders. Sidebar gained brand block, group labels, left-aligned nav,
hover/active-indicator states within the palette. Tests: 160 passed,
6 skipped. Visual verification pending peher's Streamlit restart — a
running old process keeps serving old code; graph/data unchanged, no
re-ingestion or evaluation needed for this fix.
