"""t-SNE/UMAP cluster plots (Plotly/Matplotlib), PyVis graph, evaluation charts.
Heavy libs imported lazily; functions raise ImportError with guidance.
Pure graph preparation (dedupe/filter/bound) is importable without heavy deps."""
from __future__ import annotations
import html as _html
import json as _json
from pathlib import Path

# Preserved theme palette (must match app.py).
PALETTE = {"sidebar": "#101D31", "accent": "#087F79", "secondary": "#55D6BE",
           "bg": "#F5F7FB", "card": "#FFFFFF", "text": "#18253B",
           "secondary_text": "#738399", "border": "#E0E6EF"}
NODE_COLORS = {"Article": "#101D31", "Chunk": "#087F79", "Entity": "#55D6BE"}
NODE_SHAPES = {"Article": "box", "Chunk": "dot", "Entity": "diamond"}
NODE_SIZES = {"Article": 22, "Chunk": 14, "Entity": 16}
CHART_COLORS = ["#087F79", "#101D31", "#55D6BE", "#738399", "#0AA79B", "#3E5C82"]


def prepare_graph(nodes, edges, kinds=None, search: str = "",
                  max_nodes: int = 120) -> dict:
    """Dedupe, kind-filter, optionally keep only the neighbourhood of nodes
    whose label matches `search`, and bound the node count (highest-degree
    nodes first, original order as tiebreak) so PyVis stays readable/fast.
    Returns {"nodes", "edges", "truncated", "total_nodes"}; edges only ever
    reference kept nodes. Pure logic — unit-testable without PyVis."""
    seen, uniq = set(), []
    for n in nodes or []:
        nid = n.get("id")
        if nid is None or nid in seen:
            continue
        if kinds is not None and n.get("kind") not in kinds:
            continue
        seen.add(nid)
        uniq.append({"id": nid, "label": str(n.get("label") or nid),
                     "kind": n.get("kind") or "Unknown"})
    ids = {n["id"] for n in uniq}
    edge_seen, uniq_edges = set(), []
    for e in edges or []:
        key = (e.get("source"), e.get("target"), e.get("type", ""))
        if key in edge_seen or key[0] not in ids or key[1] not in ids:
            continue
        edge_seen.add(key)
        uniq_edges.append({"source": key[0], "target": key[1], "type": key[2]})
    term = (search or "").strip().lower()
    if term:
        matched = {n["id"] for n in uniq if term in n["label"].lower()}
        keep = set(matched)
        for e in uniq_edges:  # 1-hop neighbourhood of matches
            if e["source"] in matched:
                keep.add(e["target"])
            if e["target"] in matched:
                keep.add(e["source"])
        uniq = [n for n in uniq if n["id"] in keep]
        ids = {n["id"] for n in uniq}
        uniq_edges = [e for e in uniq_edges
                      if e["source"] in ids and e["target"] in ids]
    total = len(uniq)
    truncated = False
    if max_nodes and total > max_nodes:
        degree = {n["id"]: 0 for n in uniq}
        for e in uniq_edges:
            degree[e["source"]] += 1
            degree[e["target"]] += 1
        ranked = sorted(range(total),
                        key=lambda i: (-degree[uniq[i]["id"]], i))[:max_nodes]
        keep_idx = set(ranked)
        uniq = [n for i, n in enumerate(uniq) if i in keep_idx]
        ids = {n["id"] for n in uniq}
        uniq_edges = [e for e in uniq_edges
                      if e["source"] in ids and e["target"] in ids]
        truncated = True
    return {"nodes": uniq, "edges": uniq_edges,
            "truncated": truncated, "total_nodes": total}


def node_degrees(nodes, edges) -> dict:
    degree = {n["id"]: 0 for n in nodes or []}
    for e in edges or []:
        if e.get("source") in degree:
            degree[e["source"]] += 1
        if e.get("target") in degree:
            degree[e["target"]] += 1
    return degree


def legend_items(nodes=None) -> list[dict]:
    """Legend entries with real counts when nodes are supplied."""
    counts: dict[str, int] = {}
    for n in nodes or []:
        counts[n.get("kind") or "Unknown"] = counts.get(n.get("kind") or "Unknown", 0) + 1
    kinds = list(NODE_COLORS) + [k for k in counts if k not in NODE_COLORS]
    return [{"kind": k, "color": NODE_COLORS.get(k, PALETTE["secondary_text"]),
             "shape": NODE_SHAPES.get(k, "dot"), "count": counts.get(k, 0)}
            for k in kinds]


def reduce_dimensions(embeddings, method: str = "tsne"):
    """2-D projection of real embeddings. Guards tiny/degenerate inputs;
    UMAP falls back to t-SNE only when umap-learn is not installed."""
    import numpy as np
    X = np.asarray(embeddings, dtype=float)
    if X.ndim != 2 or len(X) == 0:
        raise ValueError("embeddings must be a non-empty 2-D array")
    if len(X) < 3 or X.shape[1] < 2:
        pad = np.zeros((len(X), 2))
        pad[:, :min(2, X.shape[1])] = X[:, :2]
        return pad
    if method == "umap":
        try:
            import umap
            return umap.UMAP(n_components=2, random_state=42,
                             n_neighbors=min(15, len(X) - 1)).fit_transform(X)
        except ImportError:
            method = "tsne"  # documented fallback
    if method != "tsne":
        raise ValueError(f"unknown method {method!r}; expected tsne|umap")
    from sklearn.manifold import TSNE
    perplexity = min(30, max(2, len(X) - 1))
    if perplexity >= len(X):
        perplexity = max(1, len(X) - 1)
    return TSNE(n_components=2, perplexity=perplexity, random_state=42,
                init="pca").fit_transform(X)


def cluster_scatter(embeddings, labels, texts=None, method: str = "tsne",
                    title: str = "Semantic chunk clusters"):
    """Interactive Plotly figure coloured by cluster (real embeddings only)."""
    import plotly.express as px
    labels = list(labels)
    if len(labels) != len(embeddings):
        raise ValueError("labels and embeddings must have the same length")
    coords = reduce_dimensions(embeddings, method)
    hover = None
    if texts is not None:
        hover = [" ".join(str(t).split())[:160] for t in texts]
    fig = px.scatter(x=coords[:, 0], y=coords[:, 1],
                     color=[str(l) for l in labels],
                     hover_name=hover, title=f"{title} ({method.upper()}, "
                     f"n={len(labels)})",
                     labels={"x": "dim 1", "y": "dim 2", "color": "cluster"},
                     color_discrete_sequence=CHART_COLORS)
    fig.update_traces(marker={"size": 7, "line": {"width": 0.5,
                                                   "color": PALETTE["card"]}})
    fig.update_layout(template="plotly_white", paper_bgcolor=PALETTE["card"],
                      font={"color": PALETTE["text"]})
    return fig


def save_cluster_plot(embeddings, labels, path: Path, method: str = "tsne") -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    coords = reduce_dimensions(embeddings, method)
    fig, ax = plt.subplots(figsize=(8, 6))
    sc = ax.scatter(coords[:, 0], coords[:, 1], c=list(labels), cmap="tab10", s=18)
    ax.set_title(f"Semantic clusters ({method.upper()}, n={len(coords)})")
    fig.colorbar(sc, ax=ax, label="cluster")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def pyvis_html(nodes: list[dict], edges: list[dict], height: str = "560px",
               max_nodes: int = 120, show_edge_labels: bool = False) -> str:
    """Interactive graph: distinct colour/shape per kind, zoom/pan +
    navigation buttons, bounded/deduped input. Relationship labels are
    hidden by default (MENTIONS/HAS_CHUNK on every edge is clutter);
    hover an edge to see its type, or pass show_edge_labels=True."""
    from pyvis.network import Network
    graph = prepare_graph(nodes, edges, max_nodes=max_nodes)
    net = Network(height=height, width="100%", directed=True,
                  bgcolor=PALETTE["card"], font_color=PALETTE["text"],
                  notebook=False)
    degrees = node_degrees(graph["nodes"], graph["edges"])
    for n in graph["nodes"]:
        kind = n["kind"]
        label = n["label"] if len(n["label"]) <= 40 else n["label"][:37] + "…"
        net.add_node(
            n["id"], label=label,
            color=NODE_COLORS.get(kind, PALETTE["secondary_text"]),
            shape=NODE_SHAPES.get(kind, "dot"),
            size=NODE_SIZES.get(kind, 14),  # uniform size within each kind
            title=_html.escape(f"{kind}: {n['label']} "
                               f"({degrees.get(n['id'], 0)} connections)"))
    for e in graph["edges"]:
        net.add_edge(e["source"], e["target"], title=_html.escape(e["type"]),
                     label=e["type"] if show_edge_labels else "", arrows="to",
                     width=1,
                     color={"color": PALETTE["secondary_text"],
                            "highlight": PALETTE["accent"]})
    net.set_options(_json.dumps({
        "interaction": {"zoomView": True, "dragView": True, "dragNodes": True,
                        "navigationButtons": True, "keyboard": True,
                        "hover": True, "tooltipDelay": 120},
        "physics": {"enabled": True, "solver": "barnesHut",
                    "barnesHut": {"gravitationalConstant": -14000,
                                  "springLength": 210, "avoidOverlap": 0.8},
                    "stabilization": {"iterations": 200, "fit": True}},
        "edges": {"font": {"size": 10, "color": PALETTE["secondary_text"],
                           "strokeWidth": 0},
                  "smooth": {"type": "continuous"}},
        "nodes": {"font": {"size": 13, "color": PALETTE["text"]}},
    }))
    return net.generate_html(notebook=False)


def evaluation_chart(aggregate: dict, metrics=("recall@5", "recall@10", "mrr",
                                               "rouge_l", "bertscore_f1")):
    """Grouped bars from a real aggregate dict. Missing metrics stay gaps
    (None), never plotted as 0."""
    import plotly.graph_objects as go
    configs = [k for k, v in (aggregate or {}).items() if isinstance(v, dict)]
    fig = go.Figure()
    for i, metric in enumerate(metrics):
        fig.add_bar(name=metric, x=configs,
                    y=[aggregate[c].get(metric) for c in configs],
                    marker_color=CHART_COLORS[i % len(CHART_COLORS)],
                    hovertemplate="%{x}<br>" + metric + ": %{y:.4f}<extra></extra>")
    fig.update_layout(barmode="group", template="plotly_white",
                      title="Evaluation by configuration (missing = not evaluated)",
                      yaxis_title="score", yaxis={"range": [0, 1]},
                      paper_bgcolor=PALETTE["card"],
                      font={"color": PALETTE["text"]},
                      legend={"orientation": "h"})
    return fig




