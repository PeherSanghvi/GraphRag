"""GraphRAG — Research Intelligence. Streamlit UI (7 pages, master-prompt design).
Run: streamlit run app.py   (all data is real backend/dataset data; empty and
error states are shown honestly when Neo4j/datasets/evaluation are unavailable)
"""
import json, sys, time
from pathlib import Path
sys.path.insert(0, "src")
import streamlit as st
import streamlit.components.v1 as components

from graphrag.config import SETTINGS, Settings
from graphrag.data import read_jsonl
from graphrag.llm import LLMClient, LLMUnavailable
from graphrag.status import PAGE_GUIDE, HOW_TO_USE, setup_status, INGEST_COMMAND

st.set_page_config(page_title="GraphRAG — Research Intelligence", layout="wide",
                   initial_sidebar_state="expanded")

CSS = """
<style>
.stApp {background:#F5F7FB; color:#18253B; font-family:'Segoe UI',system-ui,sans-serif;}
section[data-testid="stSidebar"] {background:#101D31;}
section[data-testid="stSidebar"] * {color:#E6EEF7 !important;}
section[data-testid="stSidebar"] .stButton>button {background:transparent;border:1px solid transparent;
  text-align:left;width:100%;border-radius:10px;padding:.45rem .7rem;}
section[data-testid="stSidebar"] .stButton>button:hover {background:#1B2E4A;border-color:#087F79;}
.card {background:#FFFFFF;border:1px solid #E0E6EF;border-radius:16px;padding:1.1rem 1.25rem;
  box-shadow:0 2px 10px rgba(16,29,49,.06);margin-bottom:1rem;}
.metric-value {font-size:1.9rem;font-weight:700;color:#087F79;}
.metric-label {color:#738399;font-size:.85rem;text-transform:uppercase;letter-spacing:.05em;}
.accent {color:#087F79;} .muted {color:#738399;}
.stButton>button[kind="primary"] {background:#087F79;border-color:#087F79;border-radius:10px;}
.stButton>button[kind="primary"]:hover {background:#0AA79B;}
h1,h2,h3 {color:#18253B;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

PAGES = ["Research Assistant", "Knowledge Graph", "Research Library",
         "Semantic Chunking", "Model Evaluation", "RAG Comparison", "Configuration"]
GROUPS = [("WORKSPACE", PAGES[:4]), ("ANALYTICS", PAGES[4:6]), ("SYSTEM", PAGES[6:])]

def init_state():
    st.session_state.setdefault("page", "Research Assistant")
    st.session_state.setdefault("history", [])
    st.session_state.setdefault("top_k", SETTINGS.top_k)
    st.session_state.setdefault("expand_graph", True)
    st.session_state.setdefault("decompose", False)
    st.session_state.setdefault("rerank", False)
    st.session_state.setdefault("llm_provider", SETTINGS.llm_provider)
    st.session_state.setdefault("last_result", None)
    st.session_state.setdefault("library_page", 0)

init_state()

def sidebar():
    with st.sidebar:
        st.markdown("## GraphRAG")
        st.markdown("<span style='color:#55D6BE'>Research Intelligence</span>",
                    unsafe_allow_html=True)
        for group, pages in GROUPS:
            st.markdown(f"<div style='color:#738399;font-size:.75rem;margin-top:1rem'>{group}</div>",
                        unsafe_allow_html=True)
            for page in pages:
                label = ("● " if st.session_state.page == page else "○ ") + page
                if st.button(label, key=f"nav_{page}", use_container_width=True):
                    st.session_state.page = page
                    st.rerun()

def card(html):
    st.markdown(f'<div class="card">{html}</div>', unsafe_allow_html=True)

def metric_card(label, value):
    card(f'<div class="metric-label">{label}</div><div class="metric-value">{value}</div>')

@st.cache_data(show_spinner=False)
def load_articles():
    p = SETTINGS.data_dir / "processed" / "articles.jsonl"
    return list(read_jsonl(p)) if p.exists() else []

@st.cache_data(show_spinner=False)
def load_chunks(strategy):
    p = SETTINGS.data_dir / "chunks" / f"chunks_{strategy}.jsonl"
    return list(read_jsonl(p)) if p.exists() else []

@st.cache_data(show_spinner=False)
def load_evaluation():
    agg = SETTINGS.results_dir / "evaluation_aggregate.json"
    per = SETTINGS.results_dir / "evaluation_per_question.jsonl"
    return (json.loads(agg.read_text()) if agg.exists() else None,
            list(read_jsonl(per)) if per.exists() else [])

def graph_store():
    from graphrag.graph import GraphStore
    return GraphStore(SETTINGS)

def pipeline():
    from graphrag.rag_pipeline import RAGPipeline
    s = Settings(llm_provider=st.session_state.llm_provider)
    return RAGPipeline(s)

@st.cache_data(ttl=10, show_spinner=False)
def graph_stats():
    """Neo4j counts, or None if unreachable. Short TTL so counts refresh
    soon after ingestion finishes."""
    g = graph_store()
    try:
        return g.stats()
    except Exception:
        return None
    finally:
        g.close()

def page_header(page, title=None):
    st.title(title or page)
    st.markdown(f'<p class="muted">{PAGE_GUIDE[page]}</p>', unsafe_allow_html=True)

def setup_banner():
    """Plain-language first-run status: what is done, what is pending, and
    the exact next command. Returns the status dict."""
    status = setup_status(len(load_articles()), graph_stats())
    if status["ready"]:
        st.success(f"✅ {status['title']} — {status['message']}")
    else:
        st.warning(f"⏳ {status['title']}\n\n{status['message']}")
        if status["next_command"]:
            st.markdown("**Run this in your terminal (project folder), then refresh:**")
            st.code(status["next_command"], language="bash")
    return status

def how_to_use():
    with st.expander("🧭 How to use this app (start here)"):
        for step, detail in HOW_TO_USE:
            st.markdown(f"**{step}** — {detail}")
        st.markdown("**Pages:** " + " · ".join(PAGES) +
                    ". Each page explains itself at the top.")

def show_graph(nodes, edges):
    if not nodes:
        st.info("No graph data to draw yet — this is expected before ingestion. "
                f"Run: {INGEST_COMMAND}, then refresh.")
        return
    try:
        from graphrag.visualization import pyvis_html, NODE_COLORS
        components.html(pyvis_html(nodes, edges), height=580)
        st.caption("Legend: " + " · ".join(f"{k} {v}" for k, v in NODE_COLORS.items()))
    except ImportError as e:
        st.error(f"PyVis unavailable: {e}")

def evidence_cards(chunks):
    for c in chunks:
        with st.expander(f"{c['chunk_id']} · article {c['article_id']} · "
                         f"score {c['combined_score']:.3f} · graph distance {c['graph_distance']}"):
            st.write(c["text"])

# ---------------- Page 1 ----------------
def page_assistant():
    page_header("Research Assistant", "Discover scientific insights.")
    how_to_use()
    status = setup_banner()
    articles = load_articles()
    stats = graph_stats() or {}
    c1, c2, c3, c4 = st.columns(4)
    with c1: metric_card("Abstracts", f"{len(articles):,}" if articles else "Not downloaded")
    with c2: metric_card("Chunks in graph", stats.get("chunks", "—"))
    with c3: metric_card("Entities in graph", stats.get("entities", "—"))
    with c4: metric_card("Relationships", stats.get("relationships", "—"))
    suggestions = ["Does metformin improve outcomes in type 2 diabetes?",
                   "What biomarkers predict Alzheimer's disease progression?",
                   "How does vitamin D affect immune function?"]
    st.markdown("**Suggested research questions**")
    cols = st.columns(len(suggestions))
    for col, s in zip(cols, suggestions):
        if col.button(s, key=f"sug_{s[:20]}"):
            st.session_state.question = s
    question = st.text_area("Scientific question", key="question", height=90,
                            placeholder="Ask a biomedical research question…")
    mode = st.radio("Retrieval mode", ["GraphRAG", "Traditional RAG"], horizontal=True)
    if st.button("Analyze Question", type="primary"):
        if not question.strip():
            st.error("Please enter a question first.")
        elif not status["ready"]:
            st.warning("Answers need ingested chunks first — see the setup "
                       "status above for the exact command, then ask again. "
                       "(Asking now would only return 'insufficient evidence'.)")
        else:
            try:
                with st.spinner("Embedding question → vector search → graph expansion → generating…"):
                    start = time.perf_counter()
                    pipe = pipeline()
                    expand = mode == "GraphRAG" and st.session_state.expand_graph
                    if st.session_state.decompose:
                        from graphrag.optimization import retrieve_decomposed
                        out = retrieve_decomposed(pipe, question, top_k=st.session_state.top_k,
                                                  expand_graph=expand)
                        chunks = out["chunks"]
                        st.caption("Sub-questions: " + " | ".join(out["sub_questions"]))
                    else:
                        chunks = pipe.retrieve(question, top_k=st.session_state.top_k,
                                               expand_graph=expand)
                    if st.session_state.rerank:
                        from graphrag.optimization import gds_rerank
                        chunks = gds_rerank(pipe.graph, chunks)
                    result = pipe.generate(question, chunks)
                    result.update({"chunks": [c.to_dict() for c in chunks],
                                   "elapsed_s": round(time.perf_counter() - start, 2),
                                   "mode": mode, "question": question})
                st.session_state.last_result = result
                st.session_state.history.append(
                    {"question": question, "mode": mode, "elapsed_s": result["elapsed_s"]})
            except LLMUnavailable as e:
                st.error(f"LLM unavailable: {e}")
            except Exception as e:
                st.error(f"Could not answer: {e}. Is Neo4j running with data ingested? "
                         "See README setup steps.")
    result = st.session_state.last_result
    if result:
        left, right = st.columns([3, 2])
        with left:
            card(f"<h3>Answer</h3><p>{result['answer']}</p>"
                 f"<p class='muted'>{result['mode']} · {result['elapsed_s']}s</p>")
            st.markdown("**Source references**")
            for s in result.get("sources", []):
                st.markdown(f"- `{s['chunk_id']}` (article `{s['article_id']}`, score {s['score']:.3f})")
            st.markdown("**Retrieved evidence**")
            evidence_cards(result["chunks"])
        with right:
            st.markdown("### Retrieved knowledge graph")
            try:
                g = graph_store()
                try:
                    sub = g.subgraph([c["chunk_id"] for c in result["chunks"]])
                finally:
                    g.close()
                show_graph(sub["nodes"], sub["edges"])
            except Exception as e:
                st.info(f"Graph preview unavailable: {e}")
            if st.button("Explore Knowledge Graph"):
                st.session_state.page = "Knowledge Graph"; st.rerun()
    if st.session_state.history:
        st.markdown("### Session history")
        for h in reversed(st.session_state.history):
            st.markdown(f"- {h['question']} · {h['mode']} · {h['elapsed_s']}s")

# ---------------- Page 2 ----------------
def page_graph():
    page_header("Knowledge Graph")
    setup_banner()
    term = st.text_input("Entity search", placeholder="e.g. diabetes")
    kinds = st.multiselect("Node filters", ["Article", "Chunk", "Entity"],
                           default=["Article", "Chunk", "Entity"])
    try:
        g = graph_store()
        stats = g.stats()
        c1, c2, c3, c4 = st.columns(4)
        with c1: metric_card("Articles", stats["articles"])
        with c2: metric_card("Chunks", stats["chunks"])
        with c3: metric_card("Entities", stats["entities"])
        with c4: metric_card("Relationships", stats["relationships"])
        if term:
            rows = g.search_entities(term)
            if rows:
                st.dataframe(rows, use_container_width=True)
                selected = st.selectbox("Inspect entity", [r["name"] for r in rows])
                card(f"<h3>{selected}</h3><p class='muted'>Mentioned in "
                     f"{next(r['mentions'] for r in rows if r['name']==selected)} chunks</p>")
            else:
                st.info("No entities match that search.")
        result = st.session_state.last_result
        if stats["chunks"] == 0:
            st.info("The graph is empty because ingestion has not run yet — "
                    "the counts above will fill in after ingestion. "
                    f"Run: {INGEST_COMMAND}, then refresh this page.")
        elif result:
            st.markdown("### Graph retrieved for your last question")
            sub = g.subgraph([c["chunk_id"] for c in result["chunks"]])
            nodes = [n for n in sub["nodes"] if n["kind"] in kinds]
            ids = {n["id"] for n in nodes}
            edges = [e for e in sub["edges"] if e["source"] in ids and e["target"] in ids]
            show_graph(nodes, edges)
        else:
            st.markdown("### Sample of your knowledge graph")
            st.caption("A real slice of the ingested graph. Ask a question in "
                       "Research Assistant to see the subgraph for that question, "
                       "or search an entity above.")
            sub = g.sample_subgraph()
            nodes = [n for n in sub["nodes"] if n["kind"] in kinds]
            ids = {n["id"] for n in nodes}
            edges = [e for e in sub["edges"] if e["source"] in ids and e["target"] in ids]
            show_graph(nodes, edges)
        g.close()
    except Exception as e:
        st.error(f"Neo4j unavailable: {e}. Start it with docker compose up -d (see README).")

# ---------------- Page 3 ----------------
def page_library():
    page_header("Research Library")
    articles = load_articles()
    if not articles:
        st.info("No abstracts downloaded yet. Run: python scripts/download_data.py")
        return
    query = st.text_input("Search abstracts", placeholder="keyword or article ID")
    filtered = [a for a in articles if not query or query.lower() in
                (a["abstract"] + a["article_id"]).lower()]
    per_page = 10
    pages = max(1, (len(filtered) + per_page - 1) // per_page)
    st.session_state.library_page = min(st.session_state.library_page, pages - 1)
    p = st.session_state.library_page
    st.caption(f"{len(filtered):,} articles · page {p + 1} of {pages}")
    stats = graph_stats()
    if stats is not None and stats.get("chunks", 0) == 0:
        st.info("Papers are downloaded ✅ — entities per paper will appear after "
                f"graph ingestion. Run: {INGEST_COMMAND}")
    graph = graph_store() if stats is not None else None
    for a in filtered[p * per_page:(p + 1) * per_page]:
        with st.expander(f"{a['article_id']} · {a.get('title') or 'Untitled (source has no title)'}"):
            st.write(a["abstract"])
            chunks = [c for c in load_chunks("semantic") if c["article_id"] == a["article_id"]]
            if chunks:
                st.markdown("**Semantic chunks**")
                for c in chunks:
                    st.markdown(f"- `{c['chunk_id']}`: {c['text'][:200]}…")
            if graph is not None:
                try:
                    ents = graph.run(
                        "MATCH (a:Article {article_id:$id})-[:HAS_CHUNK]->(:Chunk)"
                        "-[:MENTIONS]->(e:Entity) RETURN DISTINCT e.name AS name LIMIT 30",
                        id=a["article_id"])
                    if ents:
                        st.markdown("**Entities:** " + ", ".join(e["name"] for e in ents))
                except Exception:
                    st.caption("Entities unavailable (Neo4j not connected).")
    if graph is not None:
        graph.close()
    c1, c2 = st.columns(2)
    if c1.button("← Previous", disabled=p == 0):
        st.session_state.library_page -= 1; st.rerun()
    if c2.button("Next →", disabled=p >= pages - 1):
        st.session_state.library_page += 1; st.rerun()

# ---------------- Page 4 ----------------
def page_chunking():
    page_header("Semantic Chunking")
    articles = load_articles()
    if not articles:
        st.info("No abstracts yet. Run scripts/download_data.py then scripts/build_chunks.py")
        return
    article = st.selectbox("Abstract", articles, format_func=lambda a: a["article_id"])
    card(f"<h3>Original abstract</h3><p>{article['abstract']}</p>")
    strategy = st.radio("Strategy", ["fixed", "sentence", "semantic"], horizontal=True)
    chunks = [c for c in load_chunks(strategy) if c["article_id"] == article["article_id"]]
    if not chunks:
        st.info(f"No {strategy} chunks built yet. Run: python scripts/build_chunks.py")
    else:
        from graphrag.chunker import Chunk, chunk_stats
        stats = chunk_stats([Chunk(c["article_id"], c["chunk_id"], c["text"], c["strategy"])
                             for c in chunks])
        c1, c2 = st.columns(2)
        with c1: metric_card("Chunks", stats["chunk_count"])
        with c2: metric_card("Avg tokens", stats["avg_chunk_tokens"])
        colors = ["#E6F4F2", "#EAF0FA", "#FFF4E0", "#F3EAFB", "#EAF7EA"]
        for i, c in enumerate(chunks):
            st.markdown(f'<div class="card" style="background:{colors[i % len(colors)]}">'
                        f"<b>{c['chunk_id']}</b><p>{c['text']}</p></div>",
                        unsafe_allow_html=True)
    st.markdown("### Side-by-side comparison")
    cols = st.columns(3)
    for col, s in zip(cols, ["fixed", "sentence", "semantic"]):
        cs = [c for c in load_chunks(s) if c["article_id"] == article["article_id"]]
        col.markdown(f"**{s}**: {len(cs)} chunks")
    plot = SETTINGS.results_dir / "semantic_clusters_tsne.png"
    if plot.exists():
        st.image(str(plot), caption="t-SNE semantic cluster validation")
    else:
        st.caption("Cluster plot not generated yet (scripts/build_chunks.py creates it).")

# ---------------- Page 5 ----------------
def page_evaluation():
    page_header("Model Evaluation")
    agg, per_q = load_evaluation()
    if not agg:
        setup_banner()
        st.info("Not evaluated yet — scores appear only after evaluation really "
                "runs (needs ingestion first). Start with the 10-question check: "
                "python scripts/run_evaluation.py --manual-10")
        for label in ["Recall@5", "Recall@10", "MRR", "ROUGE-L", "BERTScore"]:
            metric_card(label, "Not evaluated")
        return
    best = agg.get("semantic_graph") or next(iter(agg.values()))
    cols = st.columns(5)
    for col, (label, key) in zip(cols, [("Recall@5", "recall@5"), ("Recall@10", "recall@10"),
                                        ("MRR", "mrr"), ("ROUGE-L", "rouge_l"),
                                        ("BERTScore", "bertscore_f1")]):
        with col:
            metric_card(label, best.get(key) if best.get(key) is not None else "Not evaluated")
    try:
        from graphrag.visualization import evaluation_chart
        st.plotly_chart(evaluation_chart(agg), use_container_width=True)
    except Exception as e:
        st.caption(f"Chart unavailable: {e}")
    st.dataframe([{"config": k, **v} for k, v in agg.items()], use_container_width=True)
    if per_q:
        cfg = st.selectbox("Filter by configuration", sorted({r["config"] for r in per_q}))
        rows = [r for r in per_q if r["config"] == cfg]
        st.dataframe(rows, use_container_width=True)
        st.download_button("Download per-question results (JSONL)",
                           "\n".join(json.dumps(r) for r in per_q),
                           file_name="evaluation_per_question.jsonl")

# ---------------- Page 6 ----------------
def page_comparison():
    page_header("RAG Comparison")
    status = setup_banner()
    agg, _ = load_evaluation()
    if agg and "semantic_vector" in agg and "semantic_graph" in agg:
        rows = []
        for metric in ["recall@5", "recall@10", "mrr", "rouge_l", "bertscore_f1",
                       "retrieval_latency_s"]:
            trad, graph = agg["semantic_vector"].get(metric), agg["semantic_graph"].get(metric)
            delta = (round(graph - trad, 4) if trad is not None and graph is not None else None)
            rows.append({"metric": metric, "traditional_rag": trad,
                         "graphrag": graph, "delta": delta})
        st.dataframe(rows, use_container_width=True)
        try:
            from graphrag.visualization import evaluation_chart
            st.plotly_chart(evaluation_chart(
                {k: agg[k] for k in ("semantic_vector", "semantic_graph")}),
                use_container_width=True)
        except Exception:
            pass
    else:
        st.info("Not evaluated yet — metric comparison appears after "
                "scripts/run_evaluation.py. You can still compare answers live below.")
    question = st.text_input("Same-question comparison", key="compare_q")
    if st.button("Compare answers", type="primary") and question.strip():
        if not status["ready"]:
            st.warning("Comparison needs ingested chunks first — see the setup status above.")
            return
        try:
            with st.spinner("Running both pipelines…"):
                pipe = pipeline()
                trad = pipe.answer(question, top_k=st.session_state.top_k, expand_graph=False)
                graph = pipe.answer(question, top_k=st.session_state.top_k, expand_graph=True)
            c1, c2 = st.columns(2)
            with c1:
                card(f"<h3>Traditional RAG</h3><p>{trad['answer']}</p>"
                     f"<p class='muted'>{trad['retrieval_latency_s']}s retrieval</p>")
                evidence_cards(trad["chunks"])
            with c2:
                card(f"<h3>GraphRAG</h3><p>{graph['answer']}</p>"
                     f"<p class='muted'>{graph['retrieval_latency_s']}s retrieval</p>")
                evidence_cards(graph["chunks"])
            extra = {c["chunk_id"] for c in graph["chunks"]} - {c["chunk_id"] for c in trad["chunks"]}
            st.markdown(f"**Graph expansion impact:** {len(extra)} chunk(s) only in GraphRAG result.")
        except Exception as e:
            st.error(f"Comparison failed: {e}")

# ---------------- Page 7 ----------------
def page_configuration():
    page_header("Configuration")
    setup_banner()
    card(f"<h3>Embedding model</h3><p>{SETTINGS.embedding_model} · "
         f"{SETTINGS.embedding_dim} dimensions</p>")
    st.session_state.llm_provider = st.selectbox(
        "LLM provider", ["ollama", "openai"],
        index=["ollama", "openai"].index(st.session_state.llm_provider))
    st.session_state.top_k = st.slider("Top-k retrieval", 1, 20, st.session_state.top_k)
    st.session_state.expand_graph = st.toggle("Graph expansion", st.session_state.expand_graph)
    st.session_state.decompose = st.toggle("Query decomposition", st.session_state.decompose)
    st.session_state.rerank = st.toggle("Graph re-ranking (GDS)", st.session_state.rerank)
    try:
        g = graph_store()
        try:
            ping, plugins, counts = g.ping(), g.plugin_status(), g.stats()
        finally:
            g.close()
        st.success(f"Database connected: {ping['uri']} · APOC: {plugins['apoc']} · "
                   f"GDS: {plugins['gds']} · Articles: {counts['articles']:,} · "
                   f"Chunks: {counts['chunks']:,} · Entities: {counts['entities']:,} · "
                   f"Relationships: {counts['relationships']:,}")
    except Exception as e:
        st.error(f"Database not connected: {e}. Start it with: docker compose up -d")
    llm_status = LLMClient(Settings(llm_provider=st.session_state.llm_provider)).status()
    (st.success if llm_status["configured"] else st.warning)(
        f"LLM ({llm_status['provider']} · {llm_status['model']}): "
        f"{llm_status['guidance']} (secrets are never displayed)")
    if st.button("Reset to defaults"):
        for k in ["top_k", "expand_graph", "decompose", "rerank", "llm_provider"]:
            st.session_state.pop(k, None)
        init_state(); st.rerun()

sidebar()
{"Research Assistant": page_assistant, "Knowledge Graph": page_graph,
 "Research Library": page_library, "Semantic Chunking": page_chunking,
 "Model Evaluation": page_evaluation, "RAG Comparison": page_comparison,
 "Configuration": page_configuration}[st.session_state.page]()
