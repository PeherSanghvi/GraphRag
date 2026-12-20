"""GraphRAG — Research Intelligence. Streamlit UI (4 pages).
Run: streamlit run app.py

Pages (PDF-required only, simplified 2026-12-19 after user feedback):
Research Assistant, Knowledge Graph, Semantic Chunking, Model Evaluation.
Research Library / RAG Comparison / Configuration pages were removed from
the nav (backend code kept); connection status lives in the sidebar footer.
Navigation is a styled st.radio — every row identical width/height (the
button-CSS approach failed twice on the user's Streamlit version).
All data is real backend/dataset data; scores are never fabricated.
Importing this module has no UI side effects (main() runs only as __main__).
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
    EVALUATION_COMMAND, INGEST_COMMAND, PAGE_GUIDE, aggregate_from_rows,
    chunk_summary, eval_configs, evidence_origin, merge_partial_evaluation,
    filter_articles, fmt_count, fmt_score, fmt_seconds, rows_to_csv,
    setup_status, truncate,
)

PAGES = ["Research Assistant", "Knowledge Graph", "Semantic Chunking",
         "Model Evaluation"]
STRATEGIES = ["fixed", "sentence", "semantic"]
PALETTE = {"sidebar": "#101D31", "accent": "#087F79", "secondary": "#55D6BE",
           "bg": "#F5F7FB", "card": "#FFFFFF", "text": "#18253B",
           "secondary_text": "#738399", "border": "#E0E6EF"}

CSS = """
<style>
.stApp {background:#F5F7FB; color:#18253B; font-family:'Segoe UI',system-ui,sans-serif;}
.block-container {max-width:1300px; padding-top:2rem;}
section[data-testid="stSidebar"] {background:#101D31;}
section[data-testid="stSidebar"] * {color:#E6EEF7 !important;}
.sidebar-brand {padding:.2rem .2rem .9rem .2rem; border-bottom:1px solid #22385A;
  margin-bottom:1rem;}
.sidebar-title {color:#FFFFFF !important; font-size:1.45rem; font-weight:800;
  line-height:1.15;}
.sidebar-subtitle {color:#55D6BE !important; font-size:.86rem; font-weight:600;
  margin-top:.18rem;}
/* Navigation = styled radio rows: EVERY row identical width and height.
   (Button CSS shrank to text width on the user's Streamlit; radio labels
   are block rows by nature, so they cannot ragged-edge.) */
section[data-testid="stSidebar"] div[role="radiogroup"] {gap:.45rem;
  display:flex; flex-direction:column;}
section[data-testid="stSidebar"] div[role="radiogroup"] > label {
  display:flex !important; align-items:center; width:100% !important;
  box-sizing:border-box; height:2.6rem; min-height:2.6rem; max-height:2.6rem;
  padding:0 .85rem; margin:0 !important; border-radius:10px;
  background:#16263F; border:1px solid #2A3E5C; cursor:pointer;
  font-size:.95rem; font-weight:600;}
section[data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
  background:#1B2E4A; border-color:#087F79;}
section[data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
  background:#087F79 !important; border-color:#55D6BE !important;
  box-shadow:inset 4px 0 0 #55D6BE;}
section[data-testid="stSidebar"] div[role="radiogroup"] input {display:none;}
section[data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child {
  display:none;}
.sidebar-stats {color:#B9CBE0 !important; font-size:.82rem; line-height:1.6;
  border-top:1px solid #22385A; margin-top:1.1rem; padding-top:.8rem;}
.sidebar-stats * {color:#B9CBE0 !important;}
/* Sidebar stat cards: same width rhythm and identical height as each
   other (like the nav rows), filling the empty dark space cleanly. */
.sidebar-section {color:#7E97B5 !important; font-size:.72rem; font-weight:700;
  letter-spacing:.09em; text-transform:uppercase; margin:1.15rem 0 .45rem 0;}
.sidebar-card {display:flex; align-items:center; justify-content:space-between;
  width:100%; box-sizing:border-box; height:2.6rem; min-height:2.6rem;
  max-height:2.6rem; padding:0 .85rem; margin:0 0 .45rem 0;
  border-radius:10px; background:#16263F; border:1px solid #2A3E5C;}
.sidebar-card-label {color:#B9CBE0 !important; font-size:.86rem; font-weight:600;}
.sidebar-card-value {color:#FFFFFF !important; font-size:.95rem; font-weight:800;}
.sidebar-card-value.accent {color:#55D6BE !important;}
.card {background:#FFFFFF; border:1px solid #E0E6EF; border-radius:14px;
  padding:1rem 1.15rem; box-shadow:0 2px 10px rgba(16,29,49,.06);
  margin-bottom:1rem; overflow-wrap:anywhere;}
.metric-card {height:7rem; display:flex; flex-direction:column;
  justify-content:center;}
.metric-value {font-size:1.7rem; font-weight:700; color:#087F79;}
.metric-label {color:#738399; font-size:.8rem; text-transform:uppercase;
  letter-spacing:.05em;}
.muted {color:#738399;}
.chip {display:inline-block; background:#E6F4F2; color:#101D31;
  border:1px solid #55D6BE; border-radius:999px; padding:.1rem .6rem;
  margin:.12rem; font-size:.85rem;}
.stButton>button {width:100%; min-height:2.6rem; border-radius:10px;
  font-weight:600;}
.stButton>button[kind="primary"],
button[data-testid="stBaseButton-primary"] {background:#087F79 !important;
  border-color:#087F79 !important; color:#FFFFFF !important;}
.stButton>button[kind="primary"]:hover,
button[data-testid="stBaseButton-primary"]:hover {background:#0AA79B !important;}
h1,h2,h3 {color:#18253B;}
@media (max-width: 760px) { .block-container {padding-left:1rem; padding-right:1rem;} }
</style>
"""


def _cache_data(**kwargs):
    if st is None:
        return lambda fn: fn
    return st.cache_data(**kwargs)


def _cache_resource(**kwargs):
    if st is None:
        return lambda fn: fn
    return st.cache_resource(**kwargs)


def esc(value) -> str:
    return html.escape(str(value if value is not None else ""))


def init_state():
    defaults = {"page": "Research Assistant", "history": [],
                "last_result": None, "top_k": SETTINGS.top_k}
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)
    if st.session_state.page not in PAGES:  # old 7-page session state
        st.session_state.page = "Research Assistant"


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
def _evaluation_cached(agg_stamp, per_stamp, ret_stamp, gen_stamp):
    agg_path, per_path = Path(agg_stamp[0]), Path(per_stamp[0])
    agg, agg_error = None, None
    if agg_stamp[1] is not None:
        try:
            agg = json.loads(agg_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            agg_error = f"{agg_path.name} could not be parsed: {exc}"
    per_q = list(read_jsonl(per_path)) if per_stamp[1] is not None else []
    # Partial progress lives in the checkpoints during a long/resumed run;
    # reading only the final files showed "Not evaluated yet" (2026-12-20).
    ret_rows = (list(read_jsonl(Path(ret_stamp[0])))
                if ret_stamp[1] is not None else [])
    gen_rows = (list(read_jsonl(Path(gen_stamp[0])))
                if gen_stamp[1] is not None else [])
    partial_configs, partial_rows, progress = merge_partial_evaluation(
        ret_rows, gen_rows)
    stamps = (agg_stamp, per_stamp, ret_stamp, gen_stamp)
    mtimes = [s[1] for s in stamps if s[1] is not None]
    modified = (datetime.fromtimestamp(max(mtimes) / 1e9).strftime("%Y-%m-%d %H:%M")
                if mtimes else None)
    # Checkpoints newer than the aggregate = a run is in progress (or was
    # interrupted) after the last completed aggregate was written.
    ckpt_mtime = max([s[1] for s in (ret_stamp, gen_stamp)
                      if s[1] is not None], default=None)
    partial_newer = bool(partial_configs) and (
        agg_stamp[1] is None
        or (ckpt_mtime is not None and ckpt_mtime > agg_stamp[1]))
    return {"agg": agg, "per_q": per_q, "error": agg_error,
            "modified": modified, "partial_configs": partial_configs,
            "partial_rows": partial_rows, "progress": progress,
            "partial_newer": partial_newer}


def load_evaluation():
    return _evaluation_cached(
        _file_stamp(SETTINGS.results_dir / "evaluation_aggregate.json"),
        _file_stamp(SETTINGS.results_dir / "evaluation_per_question.jsonl"),
        _file_stamp(SETTINGS.results_dir
                    / "evaluation_retrieval_checkpoint.jsonl"),
        _file_stamp(SETTINGS.results_dir
                    / "evaluation_generation_checkpoint.jsonl"))


@contextmanager
def graph_store():
    from graphrag.graph import GraphStore
    store = GraphStore(SETTINGS)
    try:
        yield store
    finally:
        store.close()


@_cache_data(ttl=15, show_spinner=False)
def graph_stats():
    try:
        with graph_store() as store:
            return store.stats()
    except Exception:
        return None


@_cache_resource(show_spinner=False)
def pipeline():
    """One pipeline (embedder + Neo4j driver + LLM client) reused for every
    question — reloading the embedding model per ask was a major slowdown."""
    from graphrag.rag_pipeline import RAGPipeline
    return RAGPipeline(SETTINGS)


@_cache_data(ttl=30, show_spinner=False)
def llm_status():
    return LLMClient(SETTINGS).status()


@_cache_data(ttl=30, show_spinner=False)
def _subgraph_cached(chunk_ids, limit, relationships):
    try:
        with graph_store() as store:
            return store.subgraph(list(chunk_ids), limit=limit), None
    except Exception as exc:
        return None, str(exc)


def fetch_subgraph(chunk_ids, limit=60):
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


@_cache_data(ttl=30, show_spinner=False)
def _entity_subgraph_cached(name, limit, relationships):
    try:
        with graph_store() as store:
            return store.entity_subgraph(name, limit=limit), None
    except Exception as exc:
        return None, str(exc)


# --------------------------------------------------------------------------
def card_html(inner_html: str):
    st.markdown(f'<div class="card">{inner_html}</div>', unsafe_allow_html=True)


def page_header(page, title=None):
    st.title(title or page)
    st.markdown(f'<p class="muted">{esc(PAGE_GUIDE[page])}</p>',
                unsafe_allow_html=True)


def setup_banner():
    status = setup_status(len(load_articles()), graph_stats())
    if status["ready"]:
        st.caption(f"✅ {status['title']}")
    else:
        st.warning(f"⏳ {status['title']}\n\n{status['message']}")
        if status["next_command"]:
            st.code(status["next_command"], language="bash")
    return status


def sidebar():
    with st.sidebar:
        st.markdown(
            "<div class='sidebar-brand'><div class='sidebar-title'>GraphRAG</div>"
            "<div class='sidebar-subtitle'>Research Intelligence</div></div>",
            unsafe_allow_html=True)
        st.radio("Navigation", PAGES, key="page",
                 label_visibility="collapsed")
        stats = graph_stats() or {}
        llm = llm_status()

        def stat_card(label, value, accent=False):
            cls = "sidebar-card-value accent" if accent else "sidebar-card-value"
            return (f"<div class='sidebar-card'>"
                    f"<span class='sidebar-card-label'>{esc(label)}</span>"
                    f"<span class='{cls}'>{esc(value)}</span></div>")

        # Uniform equal-size stat cards fill the sidebar cleanly (same
        # 2.6rem height rhythm as the nav rows; no clutter, no new pages).
        cards = ["<div class='sidebar-section'>Knowledge graph</div>",
                 stat_card("Papers", fmt_count(stats.get("articles"))),
                 stat_card("Chunks", fmt_count(stats.get("chunks"))),
                 stat_card("Entities", fmt_count(stats.get("entities"))),
                 stat_card("Relationships",
                           fmt_count(stats.get("relationships"))),
                 "<div class='sidebar-section'>System</div>",
                 stat_card("Neo4j",
                           "connected ✅" if stats else "not reachable ⚠️",
                           accent=bool(stats)),
                 stat_card("LLM",
                           f"{llm.get('provider') or '—'} · "
                           f"{llm.get('model') or '—'}"
                           + (" ✅" if llm.get("ready") else " ⚠️"))]
        st.markdown("".join(cards), unsafe_allow_html=True)
        if not stats:
            st.markdown("<div class='sidebar-stats'>Run: "
                        "docker compose up -d</div>",
                        unsafe_allow_html=True)


def show_graph(nodes, edges, max_nodes=60, key_prefix="graph"):
    from graphrag.visualization import legend_items, prepare_graph
    graph = prepare_graph(nodes, edges, max_nodes=max_nodes)
    if not graph["nodes"]:
        st.info("No graph data to draw yet. Run ingestion first: "
                f"{INGEST_COMMAND}, then refresh.")
        return graph
    chips = "".join(
        f'<span class="chip"><span style="color:{item["color"]}">⬤</span> '
        f'{esc(item["kind"])} ({item["count"]})</span>'
        for item in legend_items(graph["nodes"]) if item["count"])
    st.markdown(chips, unsafe_allow_html=True)
    st.caption("Dark box = paper · teal dot = text chunk · mint diamond = "
               "medical entity. Lines connect papers to their chunks and "
               "chunks to the entities they mention. "
               f"Showing {len(graph['nodes'])} nodes · "
               f"{len(graph['edges'])} connections · scroll to zoom, "
               "drag to move, hover for details.")
    # Relationship labels are permanently OFF (user decision 2026-12-19:
    # no MENTIONS/HAS_CHUNK text on lines, no toggle). Hover a line to
    # see its type if ever needed.
    try:
        from graphrag.visualization import pyvis_html
        components.html(pyvis_html(graph["nodes"], graph["edges"],
                                   max_nodes=max_nodes,
                                   show_edge_labels=False), height=560)
    except ImportError as exc:
        st.error(f"PyVis unavailable: {exc}. Install requirements.txt, then refresh.")
    return graph


def evidence_cards(chunks, key_prefix="ev", nested=False):
    """nested=True: plain bordered cards, no expander (Streamlit forbids
    expanders inside the session-history expander — live crash 2026-12-19)."""
    if not chunks:
        st.info("No evidence chunks were retrieved for this question.")
        return
    for i, chunk in enumerate(chunks):
        label = (f"Source {i + 1} · {evidence_origin(chunk)} · "
                 f"score {fmt_score(chunk.get('combined_score'), 3)}")
        wrapper = (st.container(border=True) if nested
                   else st.expander(label))
        with wrapper:
            if nested:
                st.markdown(f"**{esc(label)}**")
            st.write(chunk.get("text") or "(chunk text missing)")


def answer_block(result, heading="Answer"):
    with st.container(border=True):
        st.markdown(f"### {heading}")
        if result.get("insufficient_evidence"):
            st.warning("No relevant passages were found for this question "
                       "in the papers. Try different wording.")
        elif result.get("weak_evidence"):
            st.caption("⚠️ Evidence is limited — answer is based on the "
                       "closest passages found.")
        st.markdown(result.get("answer") or "(no answer text returned)")
        bits = [result.get("mode") or ""]
        if result.get("elapsed_s") is not None:
            bits.append(f"took {fmt_seconds(result['elapsed_s'])}")
        st.caption(" · ".join(b for b in bits if b))
    sources = result.get("sources") or []
    if sources:
        st.markdown("**Sources**")
        for i, source in enumerate(sources, 1):
            line = f"- [{i}] score {fmt_score(source.get('score'), 3)}"
            if source.get("pubmed_url"):
                line += f" · [PubMed]({source['pubmed_url']})"
            st.markdown(line)


# ---------------- Page 1: Research Assistant ----------------
def page_assistant():
    page_header("Research Assistant", "Discover scientific insights.")
    status = setup_banner()
    suggestions = ["Does metformin improve outcomes in type 2 diabetes?",
                   "What biomarkers predict Alzheimer's disease progression?",
                   "How does vitamin D affect immune function?"]
    for col, suggestion in zip(st.columns(len(suggestions)), suggestions):
        with col:
            st.button(suggestion, key=f"sug_{suggestions.index(suggestion)}",
                      on_click=lambda s=suggestion:
                      st.session_state.__setitem__("question", s))
    question = st.text_area("Scientific question", key="question", height=80,
                            placeholder="Ask a biomedical research question…")
    mode_col, k_col = st.columns([3, 1])
    with mode_col:
        mode = st.radio("Retrieval mode", ["GraphRAG", "Traditional RAG"],
                        horizontal=True, key="assistant_mode",
                        help="GraphRAG = search + graph connections. "
                             "Traditional RAG = search only.")
    with k_col:
        st.slider("Sources", 2, 8, key="top_k",
                  help="Evidence passages used per answer. Fewer = faster.")
    st.caption("Local LLM answers usually take ~10–40 seconds; the answer "
               "streams in as it is written.")
    if st.button("Analyze Question", type="primary", key="analyze"):
        if not (question or "").strip():
            st.error("Please enter a question first.")
        elif not status["ready"]:
            st.warning("Answers need ingested chunks first — see the setup "
                       "status above, then ask again.")
        else:
            try:
                start = time.perf_counter()
                with st.status("Searching the papers…", expanded=True) as progress:
                    pipe = pipeline()
                    # strategy=None: search every ingested strategy.
                    chunks = pipe.retrieve(
                        question, top_k=int(st.session_state.top_k),
                        expand_graph=(mode == "GraphRAG"), strategy=None)
                    progress.write(f"Found {len(chunks)} passage(s) in "
                                   f"{fmt_seconds(time.perf_counter() - start)}. "
                                   "Writing answer…")
                    progress.update(label="Writing answer…", state="running")
                placeholder = st.empty()
                result, streamed = None, ""
                for kind, piece in pipe.generate_stream(question, chunks):
                    if kind == "token":
                        streamed += piece
                        placeholder.markdown(streamed + " ▌")
                    else:
                        result = piece
                placeholder.empty()
                result.update({
                    "chunks": [c.to_dict() for c in chunks], "mode": mode,
                    "question": question,
                    "elapsed_s": round(time.perf_counter() - start, 2)})
                st.session_state.last_result = result
                st.session_state.history = (
                    st.session_state.history + [result])[-20:]
            except LLMUnavailable as exc:
                st.error(f"LLM unavailable: {exc}")
            except Exception as exc:
                st.error(f"Could not answer: {exc}. Is Neo4j running "
                         "(docker compose up -d) with data ingested?")
    result = st.session_state.last_result
    if result:
        st.markdown(f"**Your question:** {result.get('question', '')}")
        left, right = st.columns([3, 2])
        with left:
            answer_block(result)
            st.markdown("**Evidence used**")
            evidence_cards(result.get("chunks") or [], "assistant")
        with right:
            st.markdown("### Retrieved knowledge graph")
            chunk_ids = [c["chunk_id"] for c in result.get("chunks") or []]
            if chunk_ids:
                sub, error = fetch_subgraph(chunk_ids, limit=60)
                if error:
                    st.info(f"Graph preview unavailable: {error}")
                else:
                    show_graph(sub["nodes"], sub["edges"], max_nodes=50,
                               key_prefix="assistant_graph")
            else:
                st.info("No retrieved chunks, so there is no graph preview.")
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


# ---------------- Page 2: Knowledge Graph ----------------
def page_graph():
    page_header("Knowledge Graph")
    setup_banner()
    stats = graph_stats()
    if stats is None:
        st.error("Neo4j is not reachable. Start it with "
                 "`docker compose up -d`, then refresh.")
        return
    if not stats.get("chunks"):
        st.info(f"Graph is empty — run ingestion first: {INGEST_COMMAND}")
        return
    term = st.text_input("Search an entity (optional)", key="entity_term",
                         placeholder="e.g. diabetes, metformin, cancer",
                         help="Shows that entity's neighbourhood. "
                              "Leave empty for a clean sample graph.")
    max_nodes = st.slider("Nodes to show", 20, 80, 40, step=10,
                          key="kg_max_nodes",
                          help="Fewer nodes = cleaner, easier to read.")
    if term.strip():
        sub, error = _entity_subgraph_cached(
            term.strip(), max_nodes * 2, stats.get("relationships"))
        heading = f"Neighbourhood of “{term.strip()}”"
        if sub is not None and not sub["nodes"]:
            st.info(f"No entity named “{term.strip()}” in the graph. "
                    "Try a shorter word, or clear the search for the sample.")
            return
    else:
        result = st.session_state.last_result
        if result and result.get("chunks"):
            sub, error = fetch_subgraph(
                [c["chunk_id"] for c in result["chunks"]], limit=max_nodes * 2)
            heading = "Graph for your last question"
        else:
            sub, error = _sample_subgraph_cached(
                max_nodes * 2, stats.get("relationships"))
            heading = "Sample of your knowledge graph"
    if error or sub is None:
        st.error(f"Could not load the graph: {error}")
        return
    st.markdown(f"### {heading}")
    graph = show_graph(sub["nodes"], sub["edges"], max_nodes=max_nodes,
                       key_prefix="kg")
    if graph["nodes"]:
        from graphrag.visualization import node_degrees
        degrees = node_degrees(graph["nodes"], graph["edges"])
        labels = {n["id"]: f"{n['kind']}: {truncate(n['label'], 60)}"
                  for n in graph["nodes"]}
        chosen = st.selectbox("Node details", list(labels),
                              format_func=lambda nid: labels[nid],
                              key="kg_node")
        node = next(n for n in graph["nodes"] if n["id"] == chosen)
        neighbours = sorted({
            labels[e["target"]] if e["source"] == chosen else labels[e["source"]]
            for e in graph["edges"] if chosen in (e["source"], e["target"])
            and (e["target"] if e["source"] == chosen else e["source"]) in labels})
        with st.container(border=True):
            st.markdown(f"**{node['kind']}** — {esc(truncate(node['label'], 300))}")
            st.caption(f"{degrees.get(chosen, 0)} connection(s) shown")
            if neighbours:
                st.markdown("Connected to: " + "; ".join(neighbours[:15]))


# ---------------- Page 3: Semantic Chunking ----------------
def _chunks_for_article(article, strategy):
    from_file = [c for c in load_chunks(strategy)
                 if c.get("article_id") == article["article_id"]]
    if from_file:
        return from_file
    if strategy in ("fixed", "sentence"):
        from graphrag.chunker import chunk_article
        return [c.to_dict() for c in chunk_article(article, strategy)]
    cached = st.session_state.get("semantic_live", {})
    if cached.get("article_id") == article["article_id"]:
        return cached["chunks"]
    return []


def page_chunking():
    page_header("Semantic Chunking")
    articles = load_articles()
    if not articles:
        st.info("No abstracts yet. Run: python scripts/download_data.py "
                "--corpus-size 5000, then python scripts/build_chunks.py")
        return
    search = st.text_input("Find an abstract", key="chunk_search",
                           placeholder="keyword (optional)")
    matches = filter_articles(articles, search)
    if not matches:
        st.info("No abstracts match that search.")
        return
    options = matches[:200]
    by_id = {a["article_id"]: a for a in options}
    article_id = st.selectbox(
        "Abstract", list(by_id), key="chunk_article",
        format_func=lambda aid: truncate(by_id[aid].get("abstract"), 80))
    article = by_id[article_id]
    with st.container(border=True):
        st.markdown("### Original abstract")
        st.write(article.get("abstract") or "(abstract missing)")
    strategy = st.radio(
        "Strategy", STRATEGIES, horizontal=True, key="chunk_strategy",
        help="fixed = 100-token windows · sentence = whole sentences · "
             "semantic = sentences grouped by meaning.")
    chunks = _chunks_for_article(article, strategy)
    if chunks:
        summary = chunk_summary(chunks)
        st.caption(f"{summary['chunk_count']} chunks · avg "
                   f"{summary['avg_tokens']} tokens · max "
                   f"{summary['max_tokens']}")
        colors = ["#E6F4F2", "#EAF0FA", "#FFF4E0", "#F3EAFB", "#EAF7EA"]
        for i, chunk in enumerate(chunks):
            text = chunk.get("text") or ""
            card_html(
                f'<div style="background:{colors[i % len(colors)]};'
                f'border-radius:10px;padding:.6rem .8rem">'
                f"<b>Chunk {i + 1}</b> <span class='muted'>"
                f"({len(text.split())} tokens)</span>"
                f"<p>{esc(text)}</p></div>")
    elif strategy == "semantic":
        st.info("Semantic chunks for this abstract are not built yet.")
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
    st.markdown("### Same abstract, 3 strategies")
    for col, name in zip(st.columns(3), STRATEGIES):
        with col:
            side = _chunks_for_article(article, name)
            st.markdown(f"**{name}**")
            if side:
                summary = chunk_summary(side)
                st.caption(f"{summary['chunk_count']} chunk(s) · avg "
                           f"{summary['avg_tokens']} tokens")
                for i, chunk in enumerate(side, 1):
                    with st.expander(
                            f"Chunk {i} · "
                            f"{len(str(chunk.get('text') or '').split())} tokens"):
                        st.write(chunk.get("text") or "")
            else:
                st.caption("Not built yet.")
    st.markdown("### Cluster plot (t-SNE of real chunk embeddings)")
    plot = SETTINGS.results_dir / "semantic_clusters_tsne.png"
    if plot.exists():
        st.image(str(plot), caption="Saved t-SNE cluster validation")
    available = [s for s in STRATEGIES if load_chunks(s)]
    if not available:
        st.caption("No chunk files yet. Run: python scripts/build_chunks.py")
        return
    if st.button("Compute cluster plot (200 semantic chunks)",
                 key="compute_plot"):
        all_chunks = load_chunks("semantic") or load_chunks(available[0])
        step = max(1, len(all_chunks) // 200)
        sample = all_chunks[::step][:200]
        try:
            with st.spinner(f"Embedding {len(sample)} chunks, running t-SNE…"):
                from graphrag.embeddings import get_embedder
                from graphrag.visualization import cluster_scatter
                embeddings = get_embedder(SETTINGS.embedding_model).encode(
                    [c.get("text") or "" for c in sample])
                labels = [c.get("cluster_id") if c.get("cluster_id") is not None
                          else "unclustered" for c in sample]
                fig = cluster_scatter(
                    embeddings, labels,
                    texts=[c.get("text") or "" for c in sample],
                    method="tsne", title="Semantic chunk clusters")
            st.session_state.cluster_plot = fig
        except Exception as exc:
            st.error(f"Cluster plot failed: {exc}")
    if st.session_state.get("cluster_plot") is not None:
        st.plotly_chart(st.session_state.cluster_plot, use_container_width=True)


# ---------------- Page 4: Model Evaluation ----------------
def page_evaluation():
    page_header("Model Evaluation")
    ev = load_evaluation()
    agg, per_q, error, modified = (ev["agg"], ev["per_q"], ev["error"],
                                   ev["modified"])
    configs = eval_configs(agg)
    if not configs and per_q:
        configs = aggregate_from_rows(per_q)
    # Partial checkpoint scores win when they are newer than the last
    # completed aggregate (run in progress / interrupted / resumed).
    is_partial = bool(ev["partial_newer"] and ev["partial_configs"])
    if is_partial:
        configs = ev["partial_configs"]
        per_q = ev["partial_rows"] or per_q
    if error:
        st.error(error)
    if not configs:
        st.info("Not evaluated yet. Run this once (retrieval on 200 "
                "questions, answer scoring on 25; resumable):")
        st.code(EVALUATION_COMMAND, language="bash")
        st.caption("Evaluation uses the PubMedQA contexts as its corpus "
                   "because the 5,000-paper dataset has no PubMed IDs to "
                   "match questions against (matched N was honestly 0).")
        return
    if is_partial:
        prog = ev["progress"]
        st.warning(
            "Partial results — evaluation is in progress or was "
            "interrupted (resumable, completed work is kept). "
            f"Retrieval scored: {fmt_count(prog.get('retrieval_rows'))} "
            "row(s) across configurations; answer generation scored: "
            f"{fmt_count(prog.get('generation_rows'))} row(s), BERTScore F1 "
            f"on {fmt_count(prog.get('bertscore_scored'))}. "
            "Recall@5/10 and MRR below are final for the retrieval N shown; "
            "ROUGE-L / BERTScore F1 cover completed generations only — "
            "anything pending shows “Not evaluated”, never a made-up score. "
            "Resume/finish with:")
        st.code(EVALUATION_COMMAND, language="bash")
    st.caption(f"PubMedQA-context evaluation · results updated "
               f"{modified or 'unknown'} · scores are real, never padded.")
    names = sorted(configs)
    chosen = st.selectbox(
        "Configuration", names,
        index=names.index("semantic_graph") if "semantic_graph" in names else 0,
        key="eval_config")
    best = configs[chosen]
    st.markdown(f"**{chosen}** · retrieval N = {fmt_count(best.get('n'))}"
                + (f" · generation N = {fmt_count(best.get('n_generate'))}"
                   if best.get("n_generate") else ""))
    metrics = [("Recall@5", best.get("recall@5")),
               ("Recall@10", best.get("recall@10")),
               ("MRR", best.get("mrr")),
               ("ROUGE-L", best.get("rouge_l")),
               ("BERTScore F1", best.get("bertscore_f1"))]
    for col, (label, value) in zip(st.columns(len(metrics)), metrics):
        with col:
            card_html(f'<div class="metric-card"><div class="metric-label">'
                      f'{esc(label)}</div><div class="metric-value">'
                      f'{esc(fmt_score(value))}</div></div>')
    try:
        from graphrag.visualization import evaluation_chart
        st.plotly_chart(evaluation_chart(configs), use_container_width=True)
    except Exception as exc:
        st.caption(f"Chart unavailable: {exc}")
    st.markdown("### All configurations")
    st.dataframe([{"config": name,
                   **{k: v for k, v in values.items()
                      if k != "metric_counts"}}
                  for name, values in sorted(configs.items())],
                 use_container_width=True, hide_index=True)
    st.caption("A fixed+vector · B sentence+vector · C semantic+vector · "
               "D semantic+graph expansion. Traditional RAG vs GraphRAG = "
               "C vs D.")
    if per_q:
        rows = [r for r in per_q if r.get("config") == chosen]
        st.caption(f"{fmt_count(len(rows))} scored question(s) for {chosen}")
        columns = ["pubid", "question", "recall@5", "recall@10", "mrr",
                   "rouge_l", "bertscore_f1", "status"]
        st.dataframe([{c: r.get(c) for c in columns} for r in rows],
                     use_container_width=True, hide_index=True)
        dl_csv, dl_json = st.columns(2)
        with dl_csv:
            st.download_button("Download CSV", rows_to_csv(per_q),
                               file_name="evaluation_per_question.csv",
                               mime="text/csv")
        with dl_json:
            st.download_button("Download aggregate JSON",
                               json.dumps(configs, indent=2),
                               file_name="evaluation_aggregate.json",
                               mime="application/json")


PAGE_FUNCS = {"Research Assistant": page_assistant,
              "Knowledge Graph": page_graph,
              "Semantic Chunking": page_chunking,
              "Model Evaluation": page_evaluation}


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




