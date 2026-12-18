"""t-SNE/UMAP cluster plots (Plotly/Matplotlib), PyVis graph, evaluation charts.
Heavy libs imported lazily; functions raise ImportError with guidance."""
from __future__ import annotations
from pathlib import Path

def reduce_dimensions(embeddings, method: str = "tsne"):
    import numpy as np
    X = np.asarray(embeddings, dtype=float)
    if len(X) < 3:
        return X[:, :2] if X.shape[1] >= 2 else X
    if method == "umap":
        try:
            import umap
            return umap.UMAP(n_components=2, random_state=42).fit_transform(X)
        except ImportError:
            method = "tsne"  # documented fallback
    from sklearn.manifold import TSNE
    perplexity = min(30, max(2, len(X) - 1))
    return TSNE(n_components=2, perplexity=perplexity, random_state=42,
                init="pca").fit_transform(X)

def cluster_scatter(embeddings, labels, texts=None, method: str = "tsne",
                    title: str = "Semantic chunk clusters"):
    """Interactive Plotly figure coloured by cluster."""
    import plotly.express as px
    coords = reduce_dimensions(embeddings, method)
    fig = px.scatter(x=coords[:, 0], y=coords[:, 1],
                     color=[str(l) for l in labels],
                     hover_name=texts, title=f"{title} ({method.upper()})",
                     labels={"x": "dim 1", "y": "dim 2", "color": "cluster"})
    fig.update_layout(template="plotly_white")
    return fig

def save_cluster_plot(embeddings, labels, path: Path, method: str = "tsne") -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    coords = reduce_dimensions(embeddings, method)
    fig, ax = plt.subplots(figsize=(8, 6))
    sc = ax.scatter(coords[:, 0], coords[:, 1], c=labels, cmap="tab10", s=18)
    ax.set_title(f"Semantic clusters ({method.upper()})")
    fig.colorbar(sc, ax=ax, label="cluster")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight"); plt.close(fig)
    return path

NODE_COLORS = {"Article": "#101D31", "Chunk": "#087F79", "Entity": "#55D6BE"}

def pyvis_html(nodes: list[dict], edges: list[dict], height: str = "560px") -> str:
    from pyvis.network import Network
    net = Network(height=height, width="100%", directed=True, bgcolor="#FFFFFF",
                  font_color="#18253B")
    for n in nodes:
        net.add_node(n["id"], label=str(n["label"])[:40],
                     color=NODE_COLORS.get(n.get("kind", ""), "#738399"),
                     title=f"{n.get('kind','')}: {n['label']}")
    for e in edges:
        net.add_edge(e["source"], e["target"], title=e.get("type", ""),
                     label=e.get("type", ""))
    net.toggle_physics(True)
    return net.generate_html()

def evaluation_chart(aggregate: dict, metrics=("recall@5", "recall@10", "mrr",
                                               "rouge_l", "bertscore_f1")):
    import plotly.graph_objects as go
    fig = go.Figure()
    for metric in metrics:
        fig.add_bar(name=metric, x=list(aggregate.keys()),
                    y=[aggregate[c].get(metric) for c in aggregate])
    fig.update_layout(barmode="group", template="plotly_white",
                      title="Evaluation by configuration", yaxis_title="score")
    return fig
