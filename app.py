"""GraphRAG — Research Intelligence. Streamlit UI (7 pages).
Run: streamlit run app.py
All data is real backend/dataset data; empty/error states are shown honestly
when Neo4j/datasets/evaluation are unavailable. Scores are never fabricated:
'Not evaluated' is shown until real result files exist.
Importing this module has no UI side effects (main() runs only as __main__,
which is how Streamlit executes it), so helpers stay import-testable.
"""
from __future__ import annotations

import html
import json
import sys
import time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

try:
    import streamlit as st
    import streamlit.components.v1 as components
except ImportError:  # VM without Streamlit: module still importable for tests
    st = None
    components = None

from graphrag.config import SETTINGS, Settings
from graphrag.data import read_jsonl
from graphrag.llm import LLMClient, LLMUnavailable
from graphrag.status import (
    EVALUATION_COMMAND, HOW_TO_USE, INGEST_COMMAND, NOT_EVALUATED, PAGE_GUIDE,
    aggregate_from_rows, article_metadata, chunk_summary, comparison_rows,
    eval_configs, eval_row_status, evidence_origin, filter_articles,
    fmt_count, fmt_score, fmt_seconds, paginate, rows_to_csv, setup_status,
    truncate,
)

PAGES = ["Research Assistant", "Knowledge Graph", "Research Library",
         "Semantic Chunking", "Model Evaluation", "RAG Comparison",
         "Configuration"]
GROUPS = [("WORKSPACE", PAGES[:4]), ("ANALYTICS", PAGES[4:6]),
          ("SYSTEM", PAGES[6:])]
STRATEGIES = ["fixed", "sentence", "semantic"]
# Preserved theme palette.
PALETTE = {"sidebar": "#101D31", "accent": "#087F79", "secondary": "#55D6BE",
           "bg": "#F5F7FB", "card": "#FFFFFF", "text": "#18253B",
           "secondary_text": "#738399", "border": "#E0E6EF"}

CSS = """
<style>
.stApp {background:#F5F7FB; color:#18253B; font-family:'Segoe UI',system-ui,sans-serif;}
.block-container {max-width:1400px; padding-top:2rem;}
section[data-testid="stSidebar"] {background:#101D31;}
section[data-testid="stSidebar"] * {color:#E6EEF7 !important;}
/* Nav buttons: !important + stBaseButton selectors because Streamlit's own
   secondary/primary button styles otherwise win (live screenshot
   2026-12-19: inactive = white bg with near-invisible pale text, active =
   off-palette red). Inactive: light text on dark sidebar; active: accent. */
section[data-testid="stSidebar"] .stButton>button,
section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] {
  background:#16263F !important; color:#E6EEF7 !important;
  border:1px solid #2A3E5C !important; text-align:left; width:100%;
  border-radius:10px; padding:.45rem .7rem;}
section[data-testid="stSidebar"] .stButton>button *,
section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] *,
section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] * {
  color:#E6EEF7 !important;}
section[data-testid="stSidebar"] .stButton>button:hover,
section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]:hover {
  background:#1B2E4A !important; border-color:#087F79 !important;
  color:#FFFFFF !important;}
section[data-testid="stSidebar"] .stButton>button:focus-visible,
section[data-testid="stSidebar"] button[data-testid^="stBaseButton-"]:focus-visible {
  outline:2px solid #55D6BE !important; outline-offset:2px;}
section[data-testid="stSidebar"] .stButton>button[kind="primary"],
section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {
  background:#087F79 !important; border-color:#55D6BE !important;
  color:#FFFFFF !important; font-weight:700;}
section[data-testid="stSidebar"] .stButton>button[kind="primary"]:hover,
section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"]:hover {
  background:#0AA79B !important; color:#FFFFFF !important;}
/* Sidebar polish: brand, group labels, alignment, active indicator.
   Specific classes + !important so Streamlit defaults cannot win. */
section[data-testid="stSidebar"] .block-container,
section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {padding-top:1.4rem;}
.sidebar-brand {padding:.2rem .2rem .9rem .2rem; border-bottom:1px solid #22385A;
  margin-bottom:.4rem;}
.sidebar-title {color:#FFFFFF !important; font-size:1.45rem; font-weight:800;
  letter-spacing:.01em; line-height:1.15;}
.sidebar-subtitle {color:#55D6BE !important; font-size:.86rem; font-weight:600;
  margin-top:.18rem;}
.sidebar-group {color:#8FA6C4 !important; font-size:.72rem; font-weight:700;
  letter-spacing:.14em; text-transform:uppercase; margin:1.05rem .2rem .45rem .2rem;}
/* Uniform full-width nav: Streamlit wraps each button in element
   containers that shrink to text width (live screenshot 2026-12-19:
   ragged right edge, every inactive button a different width), so the
   containers themselves must be forced to full sidebar width too. */
section[data-testid="stSidebar"] [data-testid="stElementContainer"]:has(.stButton),
section[data-testid="stSidebar"] .stButton {
  width:100% !important; max-width:100% !important; display:block !important;
  box-sizing:border-box !important;}
section[data-testid="stSidebar"] .stButton {margin-bottom:.42rem;}
section[data-testid="stSidebar"] .stButton>button,
section[data-testid="stSidebar"] button[data-testid^="stBaseButton-"] {
  width:100% !important; max-width:100% !important; display:flex !important;
  box-sizing:border-box !important; justify-content:flex-start !important;
  align-items:center !important; min-height:2.55rem; height:2.55rem;
  padding:.45rem .8rem !important; font-size:.95rem; font-weight:600;
  white-space:nowrap; transition:background .15s ease,
  border-color .15s ease, transform .15s ease;}
section[data-testid="stSidebar"] .stButton>button p {text-align:left !important;
  margin:0 !important;}
section[data-testid="stSidebar"] .stButton>button:hover {transform:translateX(2px);}
section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {
  box-shadow:inset 4px 0 0 #55D6BE, 0 4px 14px rgba(8,127,121,.35) !important;}
.sidebar-stats {color:#B9CBE0 !important; font-size:.82rem; line-height:1.5;
  border-top:1px solid #22385A; margin-top:1rem; padding-top:.8rem;}
.sidebar-stats * {color:#B9CBE0 !important;}
.card {background:#FFFFFF; border:1px solid #E0E6EF; border-radius:16px;
  padding:1.1rem 1.25rem; box-shadow:0 2px 10px rgba(16,29,49,.06);
  margin-bottom:1rem; overflow-wrap:anywhere;}
.metric-value {font-size:clamp(1.25rem,2.2vw,1.9rem); font-weight:700; color:#087F79;}
.metric-label {color:#738399; font-size:.82rem; text-transform:uppercase;
  letter-spacing:.05em;}
.accent {color:#087F79;} .muted {color:#738399;}
.chip {display:inline-block; background:#E6F4F2; color:#101D31;
  border:1px solid #55D6BE; border-radius:999px; padding:.1rem .6rem;
  margin:.12rem; font-size:.85rem;}
.stButton>button[kind="primary"],
button[data-testid="stBaseButton-primary"] {background:#087F79 !important;
  border-color:#087F79 !important; color:#FFFFFF !important;
  border-radius:10px;}
.stButton>button[kind="primary"]:hover,
button[data-testid="stBaseButton-primary"]:hover {background:#0AA79B !important;}
h1,h2,h3 {color:#18253B;}
@media (max-width: 760px) { .block-container {padding-left:1rem; padding-right:1rem;} }
</style>
"""


def _cache_data(**kwargs):
    """st.cache_data when Streamlit exists, identity decorator otherwise."""
    if st is None:
        return lambda fn: fn
    return st.cache_data(**kwargs)


def _cache_resource(**kwargs):
    if st is None:
        return lambda fn: fn
    return st.cache_resource(**kwargs)


def esc(value) -> str:
    """Escape any data/user text before it enters unsafe_allow_html markup.
    (Root-cause fix: answers/abstracts were interpolated raw into cards.)"""
    return html.escape(str(value if value is not None else ""))


def init_state():
    defaults = {
        "page": "Research Assistant", "history": [], "last_result": None,
        "compare_result": None, "library_page": 0, "library_query_seen": None,
        "top_k": SETTINGS.top_k, "expand_graph": True, "decompose": False,
        "rerank": False, "llm_provider": SETTINGS.llm_provider
        if SETTINGS.llm_provider in ("ollama", "openai") else "ollama",
        "ollama_model": SETTINGS.ollama_model,
        "openai_model": SETTINGS.openai_model,
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)


def current_settings() -> Settings:
    """Session settings (provider/model overrides); secrets stay in env/.env
    and are never copied into session state or displayed."""
    return Settings(llm_provider=st.session_state.llm_provider,
                    ollama_model=(st.session_state.ollama_model or "").strip()
                    or SETTINGS.ollama_model,
                    openai_model=(st.session_state.openai_model or "").strip()
                    or SETTINGS.openai_model,
                    top_k=int(st.session_state.top_k))


# --------------------------------------------------------------------------
# Cached data access. File caches are keyed by (path, mtime, size) so newly
# downloaded/ingested/evaluated files appear without restarting Streamlit
# (previously cache_data with no args served stale empty data all session).
# --------------------------------------------------------------------------
def _file_stamp(path: Path):
    try:
        stat = path.stat()
        return (str(path), stat.st_mtime_ns, stat.st_size)
    except OSError:
        return (str(path), None, None)


@_cache_data(show_spinner=False)
def _read_jsonl_cached(stamp):
    path = Path(stamp[0])
    return list(read_jsonl(path)) if stamp[1] is not None else []


def load_articles():
    return _read_jsonl_cached(
        _file_stamp(SETTINGS.data_dir / "processed" / "articles.jsonl"))


def load_chunks(strategy):
    return _read_jsonl_cached(
        _file_stamp(SETTINGS.data_dir / "chunks" / f"chunks_{strategy}.jsonl"))


@_cache_data(show_spinner=False)
def _chunk_index_cached(stamps):
    index: dict[str, dict[str, list[dict]]] = {}
    for strategy, stamp in zip(STRATEGIES, stamps):
        for chunk in _read_jsonl_cached(stamp):
            index.setdefault(chunk.get("article_id"), {}).setdefault(
                strategy, []).append(chunk)
    return index


def chunk_index():
    return _chunk_index_cached(tuple(
        _file_stamp(SETTINGS.data_dir / "chunks" / f"chunks_{s}.jsonl")
        for s in STRATEGIES))


@_cache_data(show_spinner=False)
def _evaluation_cached(agg_stamp, per_stamp):
    agg_path, per_path = Path(agg_stamp[0]), Path(per_stamp[0])
    agg, agg_error = None, None
    if agg_stamp[1] is not None:
        try:
            agg = json.loads(agg_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            agg_error = f"{agg_path.name} could not be parsed: {exc}"
    per_q = list(read_jsonl(per_path)) if per_stamp[1] is not None else []
    mtimes = [s[1] for s in (agg_stamp, per_stamp) if s[1] is not None]
    modified = (datetime.fromtimestamp(max(mtimes) / 1e9).strftime("%Y-%m-%d %H:%M")
                if mtimes else None)
    return agg, per_q, agg_error, modified


def load_evaluation():
    """(aggregate, per_question_rows, error, files_modified) from real files."""
    return _evaluation_cached(
        _file_stamp(SETTINGS.results_dir / "evaluation_aggregate.json"),
        _file_stamp(SETTINGS.results_dir / "evaluation_per_question.jsonl"))


@contextmanager
def graph_store():
    """GraphStore with guaranteed driver close (no leaked drivers on error)."""
    from graphrag.graph import GraphStore
    store = GraphStore(SETTINGS)
    try:
        yield store
    finally:
        store.close()


@_cache_data(ttl=10, show_spinner=False)
def graph_stats():
    """Neo4j counts, or None if unreachable. Short TTL so counts refresh
    soon after ingestion; 'Refresh status' clears it immediately."""
    try:
        with graph_store() as store:
            return store.stats()
    except Exception:
        return None


@_cache_resource(show_spinner=False)
def _pipeline_cached(provider, ollama_model, openai_model):
    """One pipeline (incl. embedding model + driver) per provider/model,
    reused across questions instead of reloading the embedder every ask."""
    from graphrag.rag_pipeline import RAGPipeline
    return RAGPipeline(Settings(llm_provider=provider,
                                ollama_model=ollama_model,
                                openai_model=openai_model))


def pipeline():
    settings = current_settings()
    return _pipeline_cached(settings.llm_provider, settings.ollama_model,
                            settings.openai_model)


@_cache_data(ttl=30, show_spinner=False)
def _llm_status_cached(provider, ollama_model, openai_model):
    return LLMClient(Settings(llm_provider=provider,
                              ollama_model=ollama_model,
                              openai_model=openai_model)).status()


def llm_status():
    settings = current_settings()
    return _llm_status_cached(settings.llm_provider, settings.ollama_model,
                              settings.openai_model)


@_cache_data(ttl=30, show_spinner=False)
def _subgraph_cached(chunk_ids, limit, relationships):
    try:
        with graph_store() as store:
            return store.subgraph(list(chunk_ids), limit=limit), None
    except Exception as exc:  # surfaced honestly in the UI
        return None, str(exc)


def fetch_subgraph(chunk_ids, limit=80):
    stats = graph_stats() or {}
    return _subgraph_cached(tuple(chunk_ids), int(limit),
                            stats.get("relationships"))


@_cache_data(ttl=30, show_spinner=False)
def _sample_subgraph_cached(limit, relationships):
    try:
        with graph_store() as store:
            return store.sample_subgraph(limit=limit), None
    except Exception as exc:
        return None, str(exc)


@_cache_data(ttl=60, show_spinner=False)
def _article_entities_cached(article_id, relationships):
    try:
        with graph_store() as store:
            rows = store.run(
                "MATCH (a:Article {article_id:$id})-[:HAS_CHUNK]->(:Chunk)"
                "-[:MENTIONS]->(e:Entity) "
                "RETURN e.name AS name, e.type AS type, count(*) AS mentions "
                "ORDER BY mentions DESC LIMIT 40", id=article_id)
            return rows, None
    except Exception as exc:
        return None, str(exc)


# --------------------------------------------------------------------------
# Shared rendering helpers
# --------------------------------------------------------------------------
def card_html(inner_html: str):
    """Card for markup built only from escaped/static parts."""
    st.markdown(f'<div class="card">{inner_html}</div>', unsafe_allow_html=True)


def metric_card(label, value, note=None):
    note_html = f'<div class="muted">{esc(note)}</div>' if note else ""
    card_html(f'<div class="metric-label">{esc(label)}</div>'
              f'<div class="metric-value">{esc(value)}</div>{note_html}')


def metric_row(items):
    cols = st.columns(len(items))
    for col, item in zip(cols, items):
        with col:
            metric_card(*item)


def page_header(page, title=None):
    st.title(title or page)
    st.markdown(f'<p class="muted">{esc(PAGE_GUIDE[page])}</p>',
                unsafe_allow_html=True)


def setup_banner():
    status = setup_status(len(load_articles()), graph_stats())
    if status["ready"]:
        st.success(f"✅ {status['title']} — {status['message']}")
    else:
        st.warning(f"⏳ {status['title']}\n\n{status['message']}")
        if status["next_command"]:
            st.markdown("**Run this in your terminal (project folder), then refresh:**")
            st.code(status["next_command"], language="bash")
    if st.button("↻ Refresh status", key="refresh_status",
                 help="Re-check Neo4j counts now (otherwise cached ~10s)."):
        graph_stats.clear()
        st.rerun()
    return status


def how_to_use():
    with st.expander("🧭 How to use this app (start here)"):
        for step, detail in HOW_TO_USE:
            st.markdown(f"**{step}** — {detail}")
        st.markdown("**Pages:** " + " · ".join(PAGES) +
                    ". Each page explains itself at the top.")


def _go_to(page):
    st.session_state.page = page


def sidebar():
    with st.sidebar:
        st.markdown(
            "<div class='sidebar-brand'><div class='sidebar-title'>GraphRAG</div>"
            "<div class='sidebar-subtitle'>Research Intelligence</div></div>",
            unsafe_allow_html=True)
        for group, pages in GROUPS:
            st.markdown(f"<div class='sidebar-group'>{esc(group)}</div>",
                        unsafe_allow_html=True)
            for page in pages:
                active = st.session_state.page == page
                st.button(("● " if active else "○ ") + page, key=f"nav_{page}",
                          use_container_width=True,
                          type="primary" if active else "secondary",
                          help=PAGE_GUIDE[page],
                          on_click=_go_to, args=(page,))
        stats = graph_stats()
        if stats is None:
            stats_text = "Neo4j: not reachable — see Configuration."
        else:
            stats_text = (f"Neo4j · {fmt_count(stats.get('chunks'))} chunks<br>"
                          f"{fmt_count(stats.get('entities'))} entities · "
                          f"{fmt_count(stats.get('relationships'))} relationships")
        st.markdown(f"<div class='sidebar-stats'>{stats_text}</div>",
                    unsafe_allow_html=True)


def show_graph(nodes, edges, max_nodes=120, search=""):
    """PyVis graph with legend/counts; honest empty/error states."""
    from graphrag.visualization import legend_items, prepare_graph
    graph = prepare_graph(nodes, edges, search=search, max_nodes=max_nodes)
    if not graph["nodes"]:
        st.info("No graph data to draw for the current filters — this is "
                f"expected before ingestion. Run: {INGEST_COMMAND}, then refresh.")
        return graph
    chips = "".join(
        f'<span class="chip"><span style="color:{item["color"]}">⬤</span> '
        f'{esc(item["kind"])} ({item["count"]})</span>'
        for item in legend_items(graph["nodes"]))
    st.markdown(chips, unsafe_allow_html=True)
    rel_types = sorted({e["type"] for e in graph["edges"] if e["type"]})
    st.caption(f"Showing {len(graph['nodes'])} nodes / {len(graph['edges'])} "
               f"relationships"
               + (f" (bounded from {graph['total_nodes']} nodes)" 
                  if graph["truncated"] else "")
               + (f" · relationship types: {', '.join(rel_types)}"
                  if rel_types else "")
               + " · scroll to zoom, drag to pan, hover a node for details.")
    try:
        from graphrag.visualization import pyvis_html
        components.html(pyvis_html(graph["nodes"], graph["edges"],
                                   max_nodes=max_nodes), height=580)
    except ImportError as exc:
        st.error(f"PyVis unavailable: {exc}. Install requirements.txt, then refresh.")
    return graph


def evidence_cards(chunks, key_prefix="ev", nested=False):
    """Evidence chunk cards. nested=True renders plain bordered cards with
    no expander — required inside the session-history expander, because
    Streamlit forbids expanders nested inside other expanders (live crash
    2026-12-19)."""
    if not chunks:
        st.info("No evidence chunks were retrieved for this question.")
        return
    for i, chunk in enumerate(chunks):
        label = (f"{key_prefix} {i + 1}. {evidence_origin(chunk)} · "
                 f"combined {fmt_score(chunk.get('combined_score'), 3)} · "
                 f"vector {fmt_score(chunk.get('score'), 3)} · "
                 f"{chunk.get('chunk_id', 'unknown chunk')}")
        # Both branches render identical content; only the wrapper differs.
        wrapper = (st.container(border=True) if nested
                   else st.expander(label))
        with wrapper:
            if nested:
                st.markdown(f"**{esc(label)}**")
            st.caption(f"Article `{chunk.get('article_id', 'unknown')}` · "
                       f"strategy `{chunk.get('strategy') or 'not recorded'}` · "
                       f"source {chunk.get('source') or 'vector'} · "
                       f"graph distance {chunk.get('graph_distance', 0)} · "
                       f"shared entities {chunk.get('shared_entities', 0)}"
                       + (f" ({', '.join(chunk['shared_entity_names'])})"
                          if chunk.get("shared_entity_names") else "")
                       + (f" · centrality {fmt_score(chunk['centrality_score'], 3)}"
                          if chunk.get("centrality_score") is not None else ""))
            st.write(chunk.get("text") or "(chunk text missing)")


def retrieval_controls(prefix, show_expand=True):
    """Controls whose values are actually passed to the backend. Widget keys
    are the session keys, so Assistant/Comparison/Configuration stay in sync."""
    cols = st.columns(4)
    with cols[0]:
        st.slider("Top-k chunks", 1, 20, key="top_k",
                  help="How many evidence chunks to retrieve per question.")
    with cols[1]:
        st.toggle("Graph expansion", key="expand_graph", disabled=not show_expand,
                  help="Also pull chunks linked via shared entities "
                       "(GraphRAG mode).")
    with cols[2]:
        st.toggle("Query decomposition", key="decompose",
                  help="Split complex questions into sub-questions first "
                       "(extra LLM call).")
    with cols[3]:
        st.toggle("Graph re-ranking (GDS)", key="rerank",
                  help="Re-rank by graph centrality. If GDS is unavailable "
                       "the backend keeps the original order.")
    return {"top_k": int(st.session_state.top_k),
            "expand_graph": bool(st.session_state.expand_graph),
            "decompose": bool(st.session_state.decompose),
            "rerank": bool(st.session_state.rerank)}


def run_retrieval(pipe, question, expand_graph, controls):
    """Retrieve (+ optional decomposition/re-ranking). Returns
    (chunks, info, retrieval_seconds); info carries sub_questions,
    decomposition_error and rerank_status for honest display."""
    start = time.perf_counter()
    info = {"sub_questions": [], "decomposition_error": None,
            "rerank_status": None}
    if controls["decompose"]:
        from graphrag.optimization import retrieve_decomposed
        # strategy=None = search every ingested strategy. The backend
        # default is "semantic", which returns nothing before semantic
        # ingestion even when fixed/sentence chunks exist.
        out = retrieve_decomposed(pipe, question, top_k=controls["top_k"],
                                  expand_graph=expand_graph, strategy=None)
        chunks = out["chunks"]
        info["sub_questions"] = out.get("sub_questions") or []
        info["decomposition_error"] = out.get("decomposition_error")
    else:
        chunks = pipe.retrieve(question, top_k=controls["top_k"],
                               expand_graph=expand_graph, strategy=None)
    if controls["rerank"] and chunks:
        from graphrag import optimization
        if hasattr(optimization, "gds_rerank_with_status"):
            chunks, info["rerank_status"] = \
                optimization.gds_rerank_with_status(pipe.graph, chunks)
        else:  # older backend: silent fallback, say so
            chunks = optimization.gds_rerank(pipe.graph, chunks)
            info["rerank_status"] = {"applied": None,
                                     "reason": "backend does not report status"}
    return chunks, info, round(time.perf_counter() - start, 2)


def answer_block(result, heading="Answer"):
    """Formatted answer; insufficient evidence is labelled, not dressed up."""
    grounded = bool(result.get("grounded")) and bool(result.get("chunks"))
    with st.container(border=True):
        st.markdown(f"### {heading}")
        if not grounded:
            st.warning("Insufficient evidence — the retrieved passages do "
                       "not support a grounded answer to this question.")
        st.markdown(result.get("answer") or "(no answer text returned)")
        bits = [result.get("mode") or ""]
        if result.get("retrieval_s") is not None:
            bits.append(f"retrieval {fmt_seconds(result['retrieval_s'])}")
        if result.get("generation_s") is not None:
            bits.append(f"generation {fmt_seconds(result['generation_s'])}")
        if result.get("elapsed_s") is not None:
            bits.append(f"total {fmt_seconds(result['elapsed_s'])}")
        st.caption(" · ".join(b for b in bits if b))
        if result.get("sub_questions"):
            st.caption("Sub-questions: " + " | ".join(result["sub_questions"]))
        if result.get("decomposition_error"):
            st.caption("Decomposition note: "
                       f"{result['decomposition_error']}")
        rerank = result.get("rerank_status") or {}
        if rerank:
            st.caption("Graph re-ranking: "
                       + ("applied" if rerank.get("applied")
                          else f"not applied ({rerank.get('reason') or 'unavailable'})"))
    sources = result.get("sources") or []
    if sources:
        st.markdown("**Source references**")
        for source in sources:
            line = (f"- `{source.get('chunk_id')}` "
                    f"(article `{source.get('article_id')}`, "
                    f"score {fmt_score(source.get('score'), 3)})")
            if source.get("pubmed_url"):  # only backend-verified PMIDs
                line += f" · [PubMed]({source['pubmed_url']})"
            st.markdown(line)


# ---------------- Page 1: Research Assistant ----------------
def page_assistant():
    page_header("Research Assistant", "Discover scientific insights.")
    how_to_use()
    status = setup_banner()
    articles, stats = load_articles(), graph_stats() or {}
    metric_row([
        ("Abstracts", fmt_count(len(articles)) if articles else "Not downloaded"),
        ("Chunks in graph", fmt_count(stats.get("chunks"))),
        ("Entities in graph", fmt_count(stats.get("entities"))),
        ("Relationships", fmt_count(stats.get("relationships"))),
    ])
    suggestions = ["Does metformin improve outcomes in type 2 diabetes?",
                   "What biomarkers predict Alzheimer's disease progression?",
                   "How does vitamin D affect immune function?"]
    st.markdown("**Suggested research questions**")
    for col, suggestion in zip(st.columns(len(suggestions)), suggestions):
        with col:
            st.button(suggestion, key=f"sug_{suggestions.index(suggestion)}",
                      on_click=lambda s=suggestion:
                      st.session_state.__setitem__("question", s))
    question = st.text_area("Scientific question", key="question", height=90,
                            placeholder="Ask a biomedical research question…",
                            help="Answers cite the exact chunks used; if the "
                                 "evidence is weak the app says so.")
    mode = st.radio("Retrieval mode", ["GraphRAG", "Traditional RAG"],
                    horizontal=True, key="assistant_mode",
                    help="GraphRAG = vector search + graph expansion. "
                         "Traditional RAG = vector search only.")
    controls = retrieval_controls("assistant", show_expand=(mode == "GraphRAG"))
    if st.button("Analyze Question", type="primary", key="analyze"):
        if not (question or "").strip():
            st.error("Please enter a question first.")
        elif not status["ready"]:
            st.warning("Answers need ingested chunks first — see the setup "
                       "status above for the exact command, then ask again. "
                       "(Asking now would only return 'insufficient evidence'.)")
        else:
            try:
                with st.status("Working on your question…", expanded=True) as progress:
                    progress.write("Embedding question and retrieving evidence…")
                    pipe = pipeline()
                    expand = mode == "GraphRAG" and controls["expand_graph"]
                    chunks, info, retrieval_s = run_retrieval(
                        pipe, question, expand, controls)
                    progress.write(f"Retrieved {len(chunks)} chunk(s) in "
                                   f"{fmt_seconds(retrieval_s)}. Generating answer…")
                    gen_start = time.perf_counter()
                    result = pipe.generate(question, chunks)
                    generation_s = round(time.perf_counter() - gen_start, 2)
                    progress.update(label="Done", state="complete")
                result.update({
                    "chunks": [c.to_dict() for c in chunks], "mode": mode,
                    "question": question,
                    "sub_questions": info["sub_questions"],
                    "decomposition_error": info["decomposition_error"],
                    "rerank_status": info["rerank_status"],
                    "retrieval_s": retrieval_s, "generation_s": generation_s,
                    "elapsed_s": round(retrieval_s + generation_s, 2),
                    "controls": {**controls, "expand_graph": expand},
                })
                st.session_state.last_result = result
                st.session_state.history = (
                    st.session_state.history + [result])[-20:]
            except LLMUnavailable as exc:
                st.error(f"LLM unavailable: {exc}")
            except Exception as exc:
                st.error(f"Could not answer: {exc}. Is Neo4j running with "
                         "data ingested? See the Configuration page.")
    result = st.session_state.last_result
    if result:
        st.markdown(f"**Your question:** {result.get('question', '')}")
        left, right = st.columns([3, 2])
        with left:
            answer_block(result)
            st.markdown("**Retrieved evidence** (vector hits vs graph-expanded)")
            evidence_cards(result.get("chunks") or [], "assistant")
        with right:
            st.markdown("### Retrieved knowledge graph")
            chunk_ids = [c["chunk_id"] for c in result.get("chunks") or []]
            if chunk_ids:
                sub, error = fetch_subgraph(chunk_ids, limit=80)
                if error:
                    st.info(f"Graph preview unavailable: {error}")
                else:
                    show_graph(sub["nodes"], sub["edges"], max_nodes=80)
            else:
                st.info("No retrieved chunks, so there is no graph preview.")
            st.button("Explore Knowledge Graph", key="goto_graph",
                      on_click=_go_to, args=("Knowledge Graph",))
    if st.session_state.history:
        st.markdown("### Session history")
        st.button("Clear history", key="clear_history",
                  on_click=lambda: st.session_state.__setitem__("history", []))
        for i, entry in enumerate(reversed(st.session_state.history)):
            with st.expander(f"#{i + 1} {entry.get('question', '')} · "
                             f"{entry.get('mode', '')} · "
                             f"{fmt_seconds(entry.get('elapsed_s'))}"):
                answer_block(entry, heading="Answer")
                evidence_cards(entry.get("chunks") or [], f"hist{i}", nested=True)
                st.button("Show as current result", key=f"reopen_{i}",
                          on_click=lambda e=entry:
                          st.session_state.__setitem__("last_result", e))


# ---------------- Page 2: Knowledge Graph ----------------
def page_graph():
    page_header("Knowledge Graph")
    status = setup_banner()
    stats = graph_stats()
    if stats is None:
        st.error("Neo4j is not reachable, so the graph cannot be drawn. "
                 "Start it with `docker compose up -d`, then use "
                 "“Refresh status” above. See Configuration for details.")
        return
    metric_row([("Articles", fmt_count(stats.get("articles"))),
                ("Chunks", fmt_count(stats.get("chunks"))),
                ("Entities", fmt_count(stats.get("entities"))),
                ("Relationships", fmt_count(stats.get("relationships")))])
    with st.form("entity_search"):
        term = st.text_input("Entity search", key="entity_term",
                             placeholder="e.g. diabetes",
                             help="Searches entity names in Neo4j.")
        submitted = st.form_submit_button("Search entities")
    kinds = st.multiselect("Node filters", ["Article", "Chunk", "Entity"],
                           default=["Article", "Chunk", "Entity"], key="kg_kinds",
                           help="Hide node types you do not want to see.")
    max_nodes = st.slider("Maximum nodes to draw", 20, 200, 80, step=10,
                          key="kg_max_nodes",
                          help="Bounds the drawing so it stays readable; "
                               "highest-degree nodes are kept.")
    only_matching = st.toggle(
        "Only show searched entity + its neighbours", value=False,
        key="kg_only_matching",
        help="UI-side filter on the loaded subgraph (backend has no "
             "entity-neighbourhood endpoint yet).")
    if submitted and term.strip():
        try:
            with st.spinner("Searching entities…"):
                with graph_store() as store:
                    st.session_state.entity_rows = store.search_entities(
                        term.strip(), limit=25)
        except Exception as exc:
            st.error(f"Entity search failed: {exc}")
            st.session_state.entity_rows = []
    rows = st.session_state.get("entity_rows") or []
    if rows:
        st.dataframe(rows, use_container_width=True, hide_index=True)
        selected = st.selectbox("Inspect entity", [r["name"] for r in rows],
                                key="inspect_entity")
        row = next(r for r in rows if r["name"] == selected)
        card_html(f"<h3>{esc(selected)}</h3><p class='muted'>Type: "
                  f"{esc(row.get('type') or 'not recorded')} · mentioned in "
                  f"{fmt_count(row.get('mentions'))} chunk(s)</p>")
    elif submitted and term.strip():
        st.info("No entities match that search.")
    if not stats.get("chunks"):
        st.info("The graph is empty because ingestion has not run yet — the "
                f"counts above will fill in after ingestion. Run: "
                f"{INGEST_COMMAND}, then refresh this page.")
        return
    result = st.session_state.last_result
    if result and result.get("chunks"):
        st.markdown("### Graph retrieved for your last question")
        st.caption(f"Question: {result.get('question', '')}")
        sub, error = fetch_subgraph(
            [c["chunk_id"] for c in result["chunks"]], limit=max_nodes * 2)
    else:
        st.markdown("### Sample of your knowledge graph")
        st.caption("A real slice of the ingested graph. Ask a question in "
                   "Research Assistant to see the subgraph for that question, "
                   "or search an entity above.")
        sub, error = _sample_subgraph_cached(max_nodes * 2,
                                             stats.get("relationships"))
    if error or sub is None:
        st.error(f"Could not load the graph: {error}")
        return
    nodes = [n for n in sub["nodes"] if n["kind"] in kinds]
    graph = show_graph(nodes, sub["edges"], max_nodes=max_nodes,
                       search=term.strip() if only_matching else "")
    if graph["nodes"]:
        from graphrag.visualization import node_degrees
        degrees = node_degrees(graph["nodes"], graph["edges"])
        labels = {n["id"]: f"{n['kind']}: {n['label']}" for n in graph["nodes"]}
        chosen = st.selectbox("Node details", list(labels),
                              format_func=lambda nid: labels[nid],
                              key="kg_node")
        node = next(n for n in graph["nodes"] if n["id"] == chosen)
        neighbours = sorted({
            labels[e["target"]] if e["source"] == chosen else labels[e["source"]]
            for e in graph["edges"] if chosen in (e["source"], e["target"])
            and (e["target"] if e["source"] == chosen else e["source"]) in labels})
        with st.container(border=True):
            st.markdown(f"**{node['kind']}** · `{node['id']}`")
            st.write(node["label"])
            st.caption(f"{degrees.get(chosen, 0)} connection(s) in the "
                       "displayed subgraph")
            if neighbours:
                st.markdown("Connected to: " + "; ".join(neighbours[:20]))


# ---------------- Page 3: Research Library ----------------
def page_library():
    page_header("Research Library")
    articles = load_articles()
    if not articles:
        st.info("No abstracts downloaded yet. Run: "
                "python scripts/download_data.py --corpus-size 5000")
        return
    query = st.text_input("Search abstracts", key="library_query",
                          placeholder="keyword, title word, or article ID",
                          help="Searches title, abstract and article ID.")
    if st.session_state.library_query_seen != query:
        st.session_state.library_query_seen = query
        st.session_state.library_page = 0
    filtered = filter_articles(articles, query)
    per_page = st.selectbox("Articles per page", [5, 10, 20], index=1,
                            key="library_per_page")
    page_items, page, total_pages = paginate(
        filtered, st.session_state.library_page, per_page)
    st.session_state.library_page = page
    st.caption(f"{fmt_count(len(filtered))} article(s) match · page "
               f"{page + 1} of {total_pages} · {fmt_count(len(articles))} "
               "downloaded in total")
    if not filtered:
        st.info("No articles match that search. Try a shorter keyword.")
        return
    stats = graph_stats()
    if stats is not None and not stats.get("chunks"):
        st.info("Papers are downloaded ✅ — entities per paper will appear "
                f"after graph ingestion. Run: {INGEST_COMMAND}")
    index = chunk_index()
    for article in page_items:
        meta = article_metadata(article)
        counts = {s: len(index.get(article["article_id"], {}).get(s, []))
                  for s in STRATEGIES}
        with st.container(border=True):
            st.markdown(f"**{meta['title']}**")
            st.caption(f"`{article['article_id']}` · {meta['pub_date']} · "
                       f"source: {meta['source']} · chunks: "
                       + ", ".join(f"{s} {counts[s]}" for s in STRATEGIES))
            st.write(truncate(article.get("abstract"), 320))
            with st.expander("Full abstract and metadata"):
                st.write(article.get("abstract") or "(abstract missing)")
                st.caption(f"Sections: {meta['sections']}")
                if meta["pubmed_url"]:
                    st.markdown(f"[View on PubMed]({meta['pubmed_url']})")
                else:
                    st.caption("No PubMed ID in the source dataset, so no "
                               "PubMed link is shown (links are never guessed).")
    st.markdown("### Inspect one article")
    chosen_id = st.selectbox(
        "Article on this page", [a["article_id"] for a in page_items],
        key="library_inspect")
    strategy = st.radio("Chunk strategy", STRATEGIES, horizontal=True,
                        key="library_strategy")
    chunks = index.get(chosen_id, {}).get(strategy, [])
    if chunks:
        summary = chunk_summary(chunks)
        metric_row([("Chunks", fmt_count(summary["chunk_count"])),
                    ("Total tokens", fmt_count(summary["total_tokens"])),
                    ("Avg tokens", summary["avg_tokens"])])
        for chunk in chunks:
            with st.expander(f"{chunk.get('chunk_id')} · "
                             f"{len(str(chunk.get('text') or '').split())} tokens"):
                st.write(chunk.get("text") or "(chunk text missing)")
    else:
        st.info(f"No {strategy} chunks for this article yet. Build chunks "
                "with: python scripts/build_chunks.py (semantic may be "
                "built later than fixed/sentence).")
    if stats is None:
        st.caption("Entities unavailable: Neo4j is not reachable.")
    elif stats.get("chunks"):
        rows, error = _article_entities_cached(chosen_id,
                                               stats.get("relationships"))
        if error:
            st.caption(f"Entities unavailable: {error}")
        elif rows:
            st.markdown("**Entities mentioned in this article**")
            st.markdown("".join(
                f'<span class="chip">{esc(r["name"])} '
                f'({fmt_count(r.get("mentions"))})</span>' for r in rows),
                unsafe_allow_html=True)
        else:
            st.caption("No entities recorded for this article in Neo4j yet.")
    prev_col, next_col = st.columns(2)
    with prev_col:
        st.button("← Previous", disabled=page == 0, key="lib_prev",
                  on_click=lambda: st.session_state.__setitem__(
                      "library_page", max(0, st.session_state.library_page - 1)))
    with next_col:
        st.button("Next →", disabled=page >= total_pages - 1, key="lib_next",
                  on_click=lambda: st.session_state.__setitem__(
                      "library_page", st.session_state.library_page + 1))


# ---------------- Page 4: Semantic Chunking ----------------
def _chunks_for_article(article, strategy):
    """(chunks, source_label). Prebuilt chunk file first; fixed/sentence can
    be computed live from the abstract (pure logic); semantic needs the
    embedding model, so it is only computed on explicit button click."""
    from_file = [c for c in load_chunks(strategy)
                 if c.get("article_id") == article["article_id"]]
    if from_file:
        return from_file, f"from data/chunks/chunks_{strategy}.jsonl"
    if strategy in ("fixed", "sentence"):
        from graphrag.chunker import chunk_article
        computed = chunk_article(article, strategy)
        return [c.to_dict() for c in computed], \
            "computed live from this abstract (no chunk file yet)"
    cached = st.session_state.get("semantic_live", {})
    if cached.get("article_id") == article["article_id"]:
        return cached["chunks"], "computed live with the embedding model"
    return [], "not built yet"


def _render_chunks(chunks, strategy):
    summary = chunk_summary(chunks)
    metric_row([("Chunks", fmt_count(summary["chunk_count"])),
                ("Total tokens", fmt_count(summary["total_tokens"])),
                ("Avg tokens", summary["avg_tokens"]),
                ("Min / max tokens",
                 f"{summary['min_tokens']} / {summary['max_tokens']}")])
    colors = ["#E6F4F2", "#EAF0FA", "#FFF4E0", "#F3EAFB", "#EAF7EA"]
    for i, chunk in enumerate(chunks):
        text = chunk.get("text") or ""
        extra = []
        if chunk.get("cluster_id") is not None:
            extra.append(f"cluster {chunk['cluster_id']}")
        if chunk.get("sentence_indices"):
            extra.append(f"sentences {chunk['sentence_indices']}")
        card_html(
            f'<div style="background:{colors[i % len(colors)]};'
            f'border-radius:10px;padding:.6rem .8rem">'
            f"<b>Chunk {i + 1} · {esc(chunk.get('chunk_id'))}</b> "
            f"<span class='muted'>({len(text.split())} tokens"
            f"{' · ' + esc(', '.join(extra)) if extra else ''})</span>"
            f"<p>{esc(text)}</p></div>")


def page_chunking():
    page_header("Semantic Chunking")
    articles = load_articles()
    if not articles:
        st.info("No abstracts yet. Run: python scripts/download_data.py "
                "--corpus-size 5000, then python scripts/build_chunks.py")
        return
    search = st.text_input("Find an abstract", key="chunk_search",
                           placeholder="keyword or article ID (optional)")
    matches = filter_articles(articles, search)
    if not matches:
        st.info("No abstracts match that search.")
        return
    options = matches[:200]
    if len(matches) > len(options):
        st.caption(f"Showing first 200 of {fmt_count(len(matches))} matches — "
                   "refine the search to narrow down.")
    by_id = {a["article_id"]: a for a in options}
    article_id = st.selectbox(
        "Abstract", list(by_id), key="chunk_article",
        format_func=lambda aid: f"{aid} · "
                                f"{truncate(by_id[aid].get('title') or by_id[aid].get('abstract'), 70)}")
    article = by_id[article_id]
    with st.container(border=True):
        st.markdown("### Original abstract")
        st.write(article.get("abstract") or "(abstract missing)")
        st.caption(f"{len(str(article.get('abstract') or '').split())} tokens · "
                   f"article `{article['article_id']}`")
    strategy = st.radio(
        "Strategy", STRATEGIES, horizontal=True, key="chunk_strategy",
        help="fixed = 100-token windows · sentence = whole sentences · "
             "semantic = sentences grouped by meaning (embeddings).")
    chunks, source = _chunks_for_article(article, strategy)
    st.caption(f"Chunks shown: {source}.")
    if chunks:
        _render_chunks(chunks, strategy)
    elif strategy == "semantic":
        st.info("Semantic chunks for this article are not built yet. Build "
                "all of them with: python scripts/build_chunks.py — or "
                "compute just this abstract now (loads the embedding model, "
                "can take a while the first time).")
        if st.button("Compute semantic chunks for this abstract",
                     key="compute_semantic"):
            try:
                with st.spinner("Embedding sentences and clustering…"):
                    from graphrag.chunker import chunk_article
                    from graphrag.embeddings import get_embedder
                    computed = chunk_article(
                        article, "semantic",
                        embedder=get_embedder(SETTINGS.embedding_model))
                st.session_state.semantic_live = {
                    "article_id": article["article_id"],
                    "chunks": [c.to_dict() for c in computed]}
                st.rerun()
            except Exception as exc:
                st.error(f"Semantic chunking failed: {exc}")
    st.markdown("### Side-by-side comparison (same abstract, 3 strategies)")
    for col, name in zip(st.columns(3), STRATEGIES):
        with col:
            side_chunks, side_source = _chunks_for_article(article, name)
            st.markdown(f"**{name}**")
            if side_chunks:
                summary = chunk_summary(side_chunks)
                st.caption(f"{summary['chunk_count']} chunk(s) · avg "
                           f"{summary['avg_tokens']} tokens · {side_source}")
                for chunk in side_chunks:
                    with st.expander(
                            f"{chunk.get('chunk_id')} · "
                            f"{len(str(chunk.get('text') or '').split())} tokens"):
                        st.write(chunk.get("text") or "")
            else:
                st.caption("Not built yet — select the semantic strategy "
                           "above to compute it, or run build_chunks.py.")
    st.markdown("### Cluster plot (t-SNE / UMAP of real chunk embeddings)")
    plot = SETTINGS.results_dir / "semantic_clusters_tsne.png"
    if plot.exists():
        st.image(str(plot), caption="Saved t-SNE cluster validation "
                                    "(scripts/build_chunks.py)")
    available = [s for s in STRATEGIES if load_chunks(s)]
    if not available:
        st.caption("No chunk files yet, so there is nothing to embed. Run: "
                   "python scripts/build_chunks.py")
        return
    plot_strategy = st.selectbox(
        "Chunks to plot", available,
        index=available.index("semantic") if "semantic" in available else 0,
        key="plot_strategy")
    all_chunks = load_chunks(plot_strategy)
    sample_size = st.slider("Sample size (guard against heavy compute)",
                            20, 500, 200, step=20, key="plot_sample",
                            help="Embeddings are computed for this many "
                                 "chunks only, evenly sampled.")
    method = st.radio("Method", ["tsne", "umap"], horizontal=True,
                      key="plot_method",
                      help="UMAP falls back to t-SNE if umap-learn is missing.")
    if st.button("Compute cluster plot", key="compute_plot"):
        step = max(1, len(all_chunks) // sample_size)
        sample = all_chunks[::step][:sample_size]
        if len(sample) < 10:
            st.warning(f"Only {len(sample)} {plot_strategy} chunk(s) exist — "
                       "too few for a meaningful plot.")
        else:
            try:
                with st.spinner(f"Embedding {len(sample)} chunks and running "
                                f"{method.upper()}…"):
                    from graphrag.embeddings import get_embedder
                    from graphrag.visualization import cluster_scatter
                    embeddings = get_embedder(
                        SETTINGS.embedding_model).encode(
                        [c.get("text") or "" for c in sample])
                    labels = [c.get("cluster_id") if c.get("cluster_id")
                              is not None else "unclustered" for c in sample]
                    fig = cluster_scatter(
                        embeddings, labels,
                        texts=[c.get("text") or "" for c in sample],
                        method=method,
                        title=f"{plot_strategy} chunk clusters")
                st.session_state.cluster_plot = {
                    "fig": fig, "sample": sample, "labels": labels,
                    "strategy": plot_strategy, "method": method,
                    "total": len(all_chunks)}
            except Exception as exc:
                st.error(f"Cluster plot failed: {exc}")
    cached_plot = st.session_state.get("cluster_plot")
    if cached_plot:
        st.caption(f"Plotted {len(cached_plot['sample'])} of "
                   f"{fmt_count(cached_plot['total'])} "
                   f"{cached_plot['strategy']} chunks "
                   f"({cached_plot['method'].upper()}). Hover a point to "
                   "see its chunk text.")
        if all(label == "unclustered" for label in cached_plot["labels"]):
            st.caption("These chunks have no stored cluster_id, so they are "
                       "shown as one honest 'unclustered' group.")
        st.plotly_chart(cached_plot["fig"], use_container_width=True)
        clusters = sorted({str(label) for label in cached_plot["labels"]})
        chosen = st.selectbox("Inspect a cluster", clusters, key="inspect_cluster")
        members = [c for c, label in zip(cached_plot["sample"],
                                         cached_plot["labels"])
                   if str(label) == chosen]
        st.caption(f"{len(members)} sampled chunk(s) in cluster {chosen}")
        for chunk in members[:10]:
            with st.expander(str(chunk.get("chunk_id"))):
                st.write(chunk.get("text") or "")


# ---------------- Page 5: Model Evaluation ----------------
def page_evaluation():
    page_header("Model Evaluation")
    agg, per_q, error, modified = load_evaluation()
    configs = eval_configs(agg)
    derived = False
    if not configs and per_q:
        configs = aggregate_from_rows(per_q)
        derived = True
    if error:
        st.error(error)
    if not configs:
        setup_banner()
        st.info("Not evaluated yet — scores appear only after evaluation "
                "really runs (needs ingestion first). Start with the "
                f"10-question check: {EVALUATION_COMMAND}")
        metric_row([(label, NOT_EVALUATED) for label, _ in
                    [("Recall@5", ""), ("Recall@10", ""), ("MRR", ""),
                     ("ROUGE-L", ""), ("BERTScore", "")]])
        return
    status_rows = eval_row_status(per_q)
    st.caption(
        f"Status: evaluated · configurations: {', '.join(sorted(configs))} · "
        f"per-question rows: {fmt_count(len(per_q))} · results files last "
        f"modified: {modified or 'unknown'}"
        + (" · aggregate computed from the per-question file" if derived else "")
        + (f" · incomplete rows: {status_rows['no_answer']} without an "
           f"answer, {status_rows['missing_bertscore']} without BERTScore, "
           f"{status_rows['no_retrieved']} with nothing retrieved"
           if per_q else ""))
    names = sorted(configs)
    chosen = st.selectbox(
        "Configuration", names,
        index=names.index("semantic_graph") if "semantic_graph" in names else 0,
        key="eval_config",
        help="Headline scores below are for this configuration.")
    best = configs[chosen]
    st.markdown(f"**{chosen}** · N = {fmt_count(best.get('n'))} question(s)")
    metric_row([("Recall@5", fmt_score(best.get("recall@5"))),
                ("Recall@10", fmt_score(best.get("recall@10"))),
                ("MRR", fmt_score(best.get("mrr"))),
                ("ROUGE-L", fmt_score(best.get("rouge_l"))),
                ("BERTScore F1", fmt_score(best.get("bertscore_f1")))])
    try:
        from graphrag.visualization import evaluation_chart
        st.plotly_chart(evaluation_chart(configs), use_container_width=True)
    except Exception as exc:
        st.caption(f"Chart unavailable: {exc}")
    st.markdown("### All configurations")
    st.dataframe([{"config": name, **values}
                  for name, values in sorted(configs.items())],
                 use_container_width=True, hide_index=True)
    if per_q:
        rows = [r for r in per_q if r.get("config") == chosen]
        search = st.text_input("Filter questions", key="eval_search",
                               placeholder="keyword in the question")
        if search.strip():
            rows = [r for r in rows
                    if search.lower() in str(r.get("question", "")).lower()]
        st.caption(f"{fmt_count(len(rows))} question row(s) for {chosen}")
        columns = ["pubid", "question", "gold_article_id", "recall@5",
                   "recall@10", "mrr", "rouge_l", "bertscore_f1",
                   "retrieval_latency_s"]
        st.dataframe([{c: r.get(c) for c in columns} for r in rows],
                     use_container_width=True, hide_index=True)
        downloads = st.columns(3)
        with downloads[0]:
            st.download_button(
                "Download CSV", rows_to_csv(per_q),
                file_name="evaluation_per_question.csv", mime="text/csv")
        with downloads[1]:
            st.download_button(
                "Download JSON", json.dumps(per_q, indent=2),
                file_name="evaluation_per_question.json",
                mime="application/json")
        with downloads[2]:
            st.download_button(
                "Download aggregate JSON", json.dumps(configs, indent=2),
                file_name="evaluation_aggregate.json",
                mime="application/json")
    else:
        st.caption("No per-question file found, so there is no per-question "
                   "table or download — aggregate scores above are from "
                   "evaluation_aggregate.json only.")


# ---------------- Page 6: RAG Comparison ----------------
def _entities_for_chunks(chunk_ids):
    sub, error = fetch_subgraph(chunk_ids, limit=120)
    if error or not sub:
        return None
    return sorted({n["label"] for n in sub["nodes"] if n["kind"] == "Entity"})


def page_comparison():
    page_header("RAG Comparison")
    status = setup_banner()
    agg, _per_q, _error, modified = load_evaluation()
    configs = eval_configs(agg)
    if "semantic_vector" in configs and "semantic_graph" in configs:
        st.markdown("### Aggregate metrics (real evaluation files)")
        st.caption(f"Traditional = semantic_vector · GraphRAG = "
                   f"semantic_graph · files modified {modified or 'unknown'}")
        rows = comparison_rows(configs["semantic_vector"],
                               configs["semantic_graph"])
        st.dataframe(rows, use_container_width=True, hide_index=True)
        st.caption("Verdicts: improvement / regression / no difference / "
                   "unavailable. Latency is lower-is-better; scores are "
                   "higher-is-better. % difference is unavailable when the "
                   "traditional value is 0 or missing.")
        try:
            from graphrag.visualization import evaluation_chart
            st.plotly_chart(evaluation_chart(
                {k: configs[k] for k in ("semantic_vector", "semantic_graph")}),
                use_container_width=True)
        except Exception as exc:
            st.caption(f"Chart unavailable: {exc}")
    else:
        st.info("Not evaluated yet — the aggregate metric comparison appears "
                "after scripts/run_evaluation.py writes real result files. "
                "You can still compare answers live below.")
    st.markdown("### Same-question live comparison")
    question = st.text_input("Question", key="compare_q",
                             placeholder="Ask one question; both pipelines answer it")
    controls = retrieval_controls("compare", show_expand=True)
    st.caption("Decomposition / re-ranking settings apply to both sides; "
               "only GraphRAG uses graph expansion.")
    if not controls["expand_graph"]:
        st.warning("Graph expansion is OFF, so the GraphRAG side will "
                   "retrieve exactly like Traditional RAG. Turn it on above "
                   "for a meaningful comparison.")
    if st.button("Compare answers", type="primary", key="compare_run"):
        if not (question or "").strip():
            st.error("Please enter a question first.")
        elif not status["ready"]:
            st.warning("Comparison needs ingested chunks first — see the "
                       "setup status above.")
        else:
            try:
                results = {}
                with st.status("Running both pipelines…", expanded=True) as progress:
                    pipe = pipeline()
                    for label, expand in [("Traditional RAG", False),
                                          ("GraphRAG", controls["expand_graph"])]:
                        progress.write(f"Running {label}…")
                        chunks, info, retrieval_s = run_retrieval(
                            pipe, question, expand, controls)
                        gen_start = time.perf_counter()
                        result = pipe.generate(question, chunks)
                        generation_s = round(time.perf_counter() - gen_start, 2)
                        result.update({
                            "chunks": [c.to_dict() for c in chunks],
                            "mode": label, "question": question,
                            "sub_questions": info["sub_questions"],
                            "decomposition_error": info["decomposition_error"],
                            "rerank_status": info["rerank_status"],
                            "retrieval_s": retrieval_s,
                            "generation_s": generation_s,
                            "elapsed_s": round(retrieval_s + generation_s, 2),
                        })
                        results[label] = result
                    progress.update(label="Done", state="complete")
                # Stored in session state so the comparison survives reruns
                # (previously it vanished on the next interaction).
                st.session_state.compare_result = {
                    "question": question, "results": results,
                    "controls": controls}
            except LLMUnavailable as exc:
                st.error(f"LLM unavailable: {exc}")
            except Exception as exc:
                st.error(f"Comparison failed: {exc}")
    comparison = st.session_state.compare_result
    if comparison:
        st.markdown(f"**Question:** {comparison['question']}")
        trad = comparison["results"]["Traditional RAG"]
        graph = comparison["results"]["GraphRAG"]
        for col, label, result in zip(
                st.columns(2), ["Traditional RAG", "GraphRAG"], [trad, graph]):
            with col:
                answer_block(result, heading=label)
                st.markdown("**Evidence**")
                evidence_cards(result.get("chunks") or [], label)
                entities = _entities_for_chunks(
                    [c["chunk_id"] for c in result.get("chunks") or []])
                if entities is None:
                    st.caption("Entities mentioned: unavailable "
                               "(Neo4j subgraph query failed).")
                elif entities:
                    st.markdown("**Entities in retrieved chunks:** "
                                + ", ".join(entities[:25]))
                else:
                    st.caption("No entities recorded for these chunks.")
        trad_ids = {c["chunk_id"] for c in trad.get("chunks") or []}
        graph_only = [c for c in graph.get("chunks") or []
                      if c["chunk_id"] not in trad_ids]
        st.markdown(f"**Graph expansion impact:** {len(graph_only)} chunk(s) "
                    "appear only in the GraphRAG result"
                    + (": " + ", ".join(f"`{c['chunk_id']}`"
                                         for c in graph_only)
                       if graph_only else "."))
        if graph_only:
            evidence_cards(graph_only, "graph_only")


# ---------------- Page 7: Configuration ----------------
def _reset_defaults():
    for key in ["top_k", "expand_graph", "decompose", "rerank",
                "llm_provider", "ollama_model", "openai_model"]:
        st.session_state.pop(key, None)
    init_state()


def page_configuration():
    page_header("Configuration")
    setup_banner()
    st.caption("Settings here apply to this browser session only; your "
               ".env file is never changed and secrets are never displayed.")
    card_html(f"<h3>Embedding model</h3><p>{esc(SETTINGS.embedding_model)} · "
              f"{SETTINGS.embedding_dim} dimensions</p>")
    st.selectbox("LLM provider", ["ollama", "openai"], key="llm_provider",
                 help="Ollama runs locally; OpenAI needs a key in your "
                      "local .env (never shown here).")
    if st.session_state.llm_provider == "ollama":
        st.text_input("Ollama model", key="ollama_model",
                      help="Must be downloaded: ollama pull <model>")
    else:
        st.text_input("OpenAI model", key="openai_model")
    retrieval_controls("config", show_expand=True)
    st.markdown("### Connectivity (actual checks)")
    if st.button("Re-check connections", key="recheck",
                 help="Clears cached Neo4j/LLM status and probes again."):
        graph_stats.clear()
        _llm_status_cached.clear()
        st.rerun()
    try:
        with st.spinner("Checking Neo4j…"):
            with graph_store() as store:
                ping = store.ping()
                plugins = store.plugin_status()
                counts = store.stats()
        st.success(
            f"Database connected: {ping.get('uri')} · APOC: "
            f"{plugins.get('apoc')} · GDS: {plugins.get('gds')} · "
            f"Articles: {fmt_count(counts.get('articles'))} · Chunks: "
            f"{fmt_count(counts.get('chunks'))} · Entities: "
            f"{fmt_count(counts.get('entities'))} · Relationships: "
            f"{fmt_count(counts.get('relationships'))}")
    except Exception as exc:
        st.error(f"Database not connected: {exc}. "
                 "Start it with: docker compose up -d")
    status = llm_status()
    (st.success if status.get("configured") else st.warning)(
        f"LLM ({status.get('provider')} · {status.get('model')}): "
        f"{status.get('guidance')} (secrets are never displayed)")
    public = current_settings().public_dict()
    st.markdown("### Effective settings (secrets excluded)")
    st.dataframe([{"setting": key, "value": str(value)}
                  for key, value in public.items()],
                 use_container_width=True, hide_index=True)
    st.button("Reset to defaults", key="reset_defaults",
              on_click=_reset_defaults)


PAGE_FUNCS = {"Research Assistant": page_assistant,
              "Knowledge Graph": page_graph,
              "Research Library": page_library,
              "Semantic Chunking": page_chunking,
              "Model Evaluation": page_evaluation,
              "RAG Comparison": page_comparison,
              "Configuration": page_configuration}


def main():
    if st is None:
        raise RuntimeError("Streamlit is not installed in this environment; "
                           "run: pip install -r requirements.txt")
    st.set_page_config(page_title="GraphRAG — Research Intelligence",
                       layout="wide", initial_sidebar_state="expanded")
    st.markdown(CSS, unsafe_allow_html=True)
    init_state()
    sidebar()
    PAGE_FUNCS[st.session_state.page]()


if __name__ == "__main__":
    main()
