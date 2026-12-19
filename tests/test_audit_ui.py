"""UI audit tests: pure helpers, graph preparation, honest empty states.

No Streamlit/Neo4j/Ollama needed. AppTest runs only where Streamlit is
installed (skipped in the VM venv, which has no streamlit)."""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

from graphrag.status import (
    NOT_EVALUATED, aggregate_from_rows, article_metadata, chunk_summary,
    comparison_rows, eval_configs, eval_row_status, evidence_origin,
    filter_articles, fmt_count, fmt_score, fmt_seconds, paginate, rows_to_csv,
    truncate,
)
from graphrag.visualization import (
    NODE_COLORS, PALETTE, legend_items, node_degrees, prepare_graph,
)

ROOT = Path(__file__).resolve().parents[1]


def _importable(module: str) -> bool:
    """Probe in a subprocess: a broken heavy dep (e.g. numpy bus-erroring
    in a tight-RAM VM) must skip, not kill the whole test session."""
    if importlib.util.find_spec(module) is None:
        return False
    try:
        return subprocess.run([sys.executable, "-c", f"import {module}"],
                              capture_output=True, timeout=60).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def load_app():
    spec = importlib.util.spec_from_file_location("graphrag_app", ROOT / "app.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- formatting / honest missing values -----------------------------------
def test_fmt_helpers_never_fabricate():
    assert fmt_count(6000) == "6,000"
    assert fmt_count(603251) == "603,251"
    assert fmt_count(None) == "—"
    assert fmt_score(None) == NOT_EVALUATED
    assert fmt_score(0.5) == "0.5000"
    assert fmt_score("junk") == NOT_EVALUATED
    assert fmt_seconds(52.63) == "52.63s"
    assert fmt_seconds(None) == "—"


def test_evidence_origin_labels():
    assert evidence_origin({"graph_distance": 0}) == "Vector search hit"
    label = evidence_origin({"graph_distance": 2, "shared_entities": 3})
    assert "Graph-expanded" in label and "3 shared entities" in label
    assert "1 shared entity" in evidence_origin(
        {"graph_distance": 2, "shared_entities": 1})


def test_truncate_and_filter_and_paginate():
    assert truncate("a  b " * 100, 10).endswith("…")
    articles = [{"article_id": "sp_1", "title": "Diabetes study",
                 "abstract": "metformin"},
                {"article_id": "sp_2", "title": None, "abstract": "vitamin d"}]
    assert [a["article_id"] for a in filter_articles(articles, "DIABETES")] == ["sp_1"]
    assert len(filter_articles(articles, "")) == 2
    items, page, pages = paginate(list(range(25)), page=99, per_page=10)
    assert (items, page, pages) == (list(range(20, 25)), 2, 3)
    assert paginate([], 5, 10) == ([], 0, 1)


def test_article_metadata_honest_no_fabricated_pubmed_link():
    meta = article_metadata({"article_id": "sp_abc", "title": None,
                             "abstract": "x"})
    assert "not provided" in meta["title"]
    assert meta["pubmed_url"] is None  # synthetic id must not become a link
    meta = article_metadata({"article_id": "123", "pubmed_id": "123",
                             "title": "T", "pub_date": "2020"})
    assert meta["pubmed_url"] == "https://pubmed.ncbi.nlm.nih.gov/123/"


def test_chunk_summary():
    summary = chunk_summary([{"text": "one two three"}, {"text": "four"}])
    assert summary == {"chunk_count": 2, "total_tokens": 4, "avg_tokens": 2.0,
                       "min_tokens": 1, "max_tokens": 3}
    assert chunk_summary([])["chunk_count"] == 0


# --- evaluation / comparison derivation ------------------------------------
def test_aggregate_from_rows_and_status():
    rows = [{"config": "semantic_graph", "recall@5": 0.5, "mrr": 1.0,
             "answer": "a", "rouge_l": 0.2, "bertscore_f1": None,
             "retrieved": ["c1"]},
            {"config": "semantic_graph", "recall@5": 1.0, "mrr": 0.0,
             "answer": None, "rouge_l": None, "bertscore_f1": None,
             "retrieved": []}]
    agg = aggregate_from_rows(rows)
    assert agg["semantic_graph"]["n"] == 2
    assert agg["semantic_graph"]["recall@5"] == 0.75
    assert agg["semantic_graph"]["bertscore_f1"] is None  # not faked as 0
    status = eval_row_status(rows)
    assert status["no_answer"] == 1 and status["missing_bertscore"] == 2
    assert status["no_retrieved"] == 1
    assert eval_configs({"a": {"n": 1}, "meta": "x"}) == {"a": {"n": 1}}
    assert eval_configs(None) == {}


def test_comparison_rows_verdicts_and_pct():
    rows = {r["metric"]: r for r in comparison_rows(
        {"recall@5": 0.5, "mrr": 0.4, "rouge_l": 0.0,
         "retrieval_latency_s": 1.0},
        {"recall@5": 0.6, "mrr": 0.4, "rouge_l": 0.1,
         "retrieval_latency_s": 1.5})}
    assert rows["recall@5"]["verdict"] == "improvement"
    assert rows["recall@5"]["abs_diff"] == 0.1
    assert rows["recall@5"]["pct_diff"] == 20.0
    assert rows["mrr"]["verdict"] == "no difference"
    assert rows["rouge_l"]["pct_diff"] is None  # divide-by-zero guarded
    assert rows["retrieval_latency_s"]["verdict"] == "regression"  # slower
    assert rows["bertscore_f1"]["verdict"] == "unavailable"
    assert comparison_rows(None, None)[0]["verdict"] == "unavailable"


def test_rows_to_csv():
    csv_text = rows_to_csv([{"config": "a", "retrieved": ["c1", "c2"]},
                            {"config": "b", "extra": 1}])
    assert "config,retrieved,extra" in csv_text
    assert "c1, c2" in csv_text
    assert rows_to_csv([]) == ""


# --- graph preparation ------------------------------------------------------
NODES = [{"id": "a1", "label": "a1", "kind": "Article"},
         {"id": "c1", "label": "c1", "kind": "Chunk"},
         {"id": "c1", "label": "dup", "kind": "Chunk"},
         {"id": "entity:diabetes", "label": "diabetes", "kind": "Entity"},
         {"id": "entity:insulin", "label": "insulin", "kind": "Entity"}]
EDGES = [{"source": "a1", "target": "c1", "type": "HAS_CHUNK"},
         {"source": "a1", "target": "c1", "type": "HAS_CHUNK"},
         {"source": "c1", "target": "entity:diabetes", "type": "MENTIONS"},
         {"source": "c1", "target": "missing", "type": "MENTIONS"}]


def test_prepare_graph_dedupes_and_drops_dangling_edges():
    graph = prepare_graph(NODES, EDGES)
    assert len(graph["nodes"]) == 4 and len(graph["edges"]) == 2
    assert graph["truncated"] is False


def test_prepare_graph_kind_filter_search_and_bound():
    graph = prepare_graph(NODES, EDGES, kinds=["Entity"])
    assert {n["kind"] for n in graph["nodes"]} == {"Entity"}
    assert graph["edges"] == []
    graph = prepare_graph(NODES, EDGES, search="diabetes")
    assert {n["id"] for n in graph["nodes"]} == {"c1", "entity:diabetes"}
    graph = prepare_graph(NODES, EDGES, max_nodes=2)
    assert graph["truncated"] is True and len(graph["nodes"]) == 2
    assert all(e["source"] in {n["id"] for n in graph["nodes"]}
               for e in graph["edges"])


def test_legend_and_degrees_and_palette():
    items = {i["kind"]: i for i in legend_items(NODES)}
    assert items["Entity"]["count"] == 2
    assert items["Article"]["color"] == "#101D31"
    assert NODE_COLORS == {"Article": "#101D31", "Chunk": "#087F79",
                           "Entity": "#55D6BE"}
    assert PALETTE["accent"] == "#087F79" and PALETTE["bg"] == "#F5F7FB"
    assert node_degrees(NODES[:2], EDGES[:1]) == {"a1": 1, "c1": 1}


def test_pyvis_html_if_available():
    if not _importable("pyvis"):
        pytest.skip("pyvis not importable in this environment")
    from graphrag.visualization import pyvis_html
    html = pyvis_html(NODES, EDGES)
    assert "diabetes" in html and "MENTIONS" in html
    assert "navigationButtons" in html  # zoom/pan controls enabled


def test_evaluation_chart_missing_is_gap_if_available():
    if not _importable("plotly"):
        pytest.skip("plotly not importable in this environment")
    from graphrag.visualization import evaluation_chart
    fig = evaluation_chart({"semantic_graph": {"recall@5": 0.5, "mrr": None}})
    ys = [trace.y for trace in fig.data]
    assert (0.5,) in [tuple(y) for y in ys]
    assert any(y[0] is None for y in ys)  # missing stays a gap, never 0


def test_reduce_dimensions_guards_if_available():
    if not (_importable("numpy") and _importable("sklearn")):
        pytest.skip("numpy/sklearn not importable in this environment")
    from graphrag.visualization import reduce_dimensions
    coords = reduce_dimensions([[0.0, 1.0], [1.0, 0.0]], "tsne")
    assert coords.shape == (2, 2)
    with pytest.raises(ValueError):
        reduce_dimensions([], "tsne")
    with pytest.raises(ValueError):
        reduce_dimensions([[0.0] * 4] * 10, "bogus")


# --- app module -------------------------------------------------------------
def test_app_importable_without_side_effects():
    app = load_app()  # must not require Streamlit or run the UI
    assert app.PAGES == ["Research Assistant", "Knowledge Graph",
                         "Research Library", "Semantic Chunking",
                         "Model Evaluation", "RAG Comparison", "Configuration"]
    assert set(app.PAGE_FUNCS) == set(app.PAGES)
    assert app.esc("<b>x</b> & y") == "&lt;b&gt;x&lt;/b&gt; &amp; y"
    for color in ("#101D31", "#087F79", "#55D6BE", "#F5F7FB", "#FFFFFF",
                  "#18253B", "#738399", "#E0E6EF"):
        assert color in app.CSS or color in json.dumps(app.PALETTE)


def test_app_wiring_regressions():
    source = (ROOT / "app.py").read_text(encoding="utf-8")
    # Decomposition must search all ingested strategies, not semantic-only.
    assert "strategy=None" in source
    # Answers/abstracts must not be interpolated raw into HTML cards.
    assert "card(f\"<h3>Answer</h3><p>{result" not in source
    assert "esc(text)" in source
    # No credentials displayed; reset + connectivity checks present.
    assert "neo4j_password" not in source and "openai_api_key" not in source
    assert "Reset to defaults" in source


def test_streamlit_apptest_all_pages():
    """Real AppTest where Streamlit exists; skipped (BLOCKED) in this VM."""
    if not _importable("streamlit"):
        pytest.skip("streamlit not installed in this environment (AppTest BLOCKED)")
    from streamlit.testing.v1 import AppTest
    for page in ["Research Assistant", "Knowledge Graph", "Research Library",
                 "Semantic Chunking", "Model Evaluation", "RAG Comparison",
                 "Configuration"]:
        at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60)
        at.session_state["page"] = page
        at.run()
        assert not at.exception, f"{page}: {at.exception}"


def test_sidebar_nav_css_readable_and_on_palette():
    # Live screenshot 2026-12-19: inactive nav white/invisible, active red.
    css = load_app().CSS
    assert 'stBaseButton-secondary' in css and 'stBaseButton-primary' in css
    assert 'background:#16263F !important' in css  # inactive: dark bg
    assert 'color:#E6EEF7 !important' in css       # inactive: light text
    assert 'background:#087F79 !important' in css  # active: palette accent
    assert ':focus-visible' in css


def test_no_nested_expanders_anywhere_in_app():
    """Live crash 2026-12-19: session-history expander contained
    evidence_cards(), which created expanders -> StreamlitAPIException.
    AST guard: no expander inside an expander, directly or via a helper
    call that is not explicitly in nested (expander-free) mode."""
    import ast
    tree = ast.parse((ROOT / "app.py").read_text())

    def is_expander_with(node):
        return (isinstance(node, ast.With) and any(
            isinstance(item.context_expr, ast.Call)
            and isinstance(item.context_expr.func, ast.Attribute)
            and item.context_expr.func.attr == "expander"
            for item in node.items))

    def walk(node, inside_expander):
        if is_expander_with(node):
            assert not inside_expander, (
                f"nested expander at line {node.lineno}")
            inside_expander = True
        if inside_expander and isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id == "evidence_cards":
                nested = any(kw.arg == "nested"
                             and isinstance(kw.value, ast.Constant)
                             and kw.value.value is True
                             for kw in node.keywords)
                assert nested, (
                    f"evidence_cards inside expander without nested=True "
                    f"at line {node.lineno}")
        for child in ast.iter_child_nodes(node):
            walk(child, inside_expander)

    walk(tree, False)
    source = (ROOT / "app.py").read_text()
    assert "nested=True" in source  # history path uses expander-free mode
    assert "st.container(border=True) if nested" in source


def test_sidebar_polish_classes_and_states():
    app = load_app()
    for cls in ("sidebar-brand", "sidebar-title", "sidebar-subtitle",
                "sidebar-group", "sidebar-stats"):
        assert cls in app.CSS
    assert "#55D6BE" in app.CSS          # subtitle / active indicator
    assert "justify-content:flex-start" in app.CSS  # left-aligned nav
    assert "box-shadow:inset 4px 0 0 #55D6BE" in app.CSS  # active marker
    # Uniform full width: containers AND buttons forced to 100% (live
    # screenshot: inactive buttons shrank to text width, ragged edge).
    assert 'stElementContainer"]:has(.stButton)' in app.CSS
    assert app.CSS.count("width:100% !important") >= 2
    assert "height:2.55rem" in app.CSS  # consistent nav height
    source = (ROOT / "app.py").read_text()
    assert "sidebar-brand" in source.split("def sidebar")[1].split("def ")[0]


def test_graph_edge_labels_hidden_by_default():
    """19 Dec video: MENTIONS/HAS_CHUNK on every edge cluttered the graph."""
    import inspect
    from graphrag.visualization import pyvis_html
    assert inspect.signature(pyvis_html).parameters[
        "show_edge_labels"].default is False
    source = (ROOT / "app.py").read_text()
    assert '"Show relationship labels", value=False' in source
    assert "show_edge_labels=show_labels" in source
    # Uniform node size within kind: no degree-based size bonus.
    viz = (ROOT / "src/graphrag/visualization.py").read_text()
    assert "min(10, degrees" not in viz


def test_ui_decluttered_no_metric_cards_or_refresh():
    source = (ROOT / "app.py").read_text()
    assert "Refresh status" not in source.split("def setup_banner")[1].split("def ")[0]
    # Metric cards only for real evaluation results, not page headers.
    assert source.count("metric_row([") == 1
    assert "Source {i + 1}" in source          # clean numbered sources
    assert "chunk_id', 'unknown chunk'" not in source  # no raw IDs in labels
    assert 'heading = (meta["title"]' in source  # abstract preview heading
