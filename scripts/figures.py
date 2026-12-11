"""Report and slide figures, drawn only from saved artifacts.

House style from figures4papers (github.com/ChenLiu-1996/figures4papers): a sans font, no top or right spines, one
blue for data, vector PDF plus a 300 dpi PNG. Figures carry no titles; the LaTeX captions say what they show.
Run: uv run python -m scripts.figures  (writes artifacts/figures/)"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from researchlens.mining import MiningEngine

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/figures"
PALETTE = {"blue_main": "#0F4D92", "blue_secondary": "#3775BA", "green_3": "#8BCF8B", "red_strong": "#B64342",
           "gray": "#767676", "teal": "#42949E", "violet": "#9A4D8E"}
BLUES = LinearSegmentedColormap.from_list("blues", ["#FFFFFF", PALETTE["blue_secondary"], PALETTE["blue_main"]])
plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": 15,
                     "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": 2,
                     "legend.frameon": False, "pdf.fonttype": 42, "svg.fonttype": "none"})


def load(name):
    return json.loads((ROOT / "artifacts" / name).read_text())


def save(fig, name, rect=(0, 0, 1, 1)):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=1, rect=rect)
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)


def network():
    papers = [json.loads(x) for x in (ROOT / "data/papers.jsonl").open(encoding="utf8") if x.strip()]
    engine = MiningEngine(papers)
    ids = sorted(engine.ids, key=lambda p: -engine.pagerank[p])[:160]
    graph = nx.DiGraph()  # nodes in the order of ids, since a subgraph view lists them in a different order each run
    graph.add_nodes_from(ids)
    graph.add_edges_from(sorted(engine.graph.subgraph(ids).edges))
    pos = nx.spring_layout(graph.to_undirected(), seed=42, iterations=180, k=0.65)
    colors = [PALETTE[c] for c in ("blue_main", "red_strong", "green_3", "teal", "violet", "gray")]
    fig, ax = plt.subplots(figsize=(10, 6))
    nx.draw_networkx_edges(graph, pos, ax=ax, width=0.6, alpha=0.2, arrows=True, arrowsize=5, node_size=50)
    nx.draw_networkx_nodes(graph, pos, ax=ax, node_size=[40 + 700 * engine.pagerank[p] / max(engine.pr) for p in graph],
                           node_color=[colors[engine.communities[p] % 6] for p in graph], edgecolors="black",
                           linewidths=0.5)
    for number, p in enumerate(ids[:3], 1):  # the captions name these papers; titles would be unreadable on a slide
        ax.annotate(str(number), pos[p], xytext=(14, 10), textcoords="offset points", fontsize=30, fontweight="bold",
                    bbox=dict(boxstyle="circle,pad=0.2", fc="white", ec="black", lw=1.2))
    ax.axis("off")
    save(fig, "network")


def architecture():
    fig, ax = plt.subplots(figsize=(12, 4.1))
    ax.set_xlim(0, 12)
    ax.set_ylim(0.1, 4.1)
    ax.axis("off")

    def box(x, y, w, h, title, body, key=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.06",
                                    fc=PALETTE["blue_main"] if key else "white", ec="black", lw=1.5))
        color = "white" if key else "black"
        ax.text(x + 0.15, y + h - 0.35, title, fontsize=12, fontweight="bold", color=color)
        ax.text(x + 0.15, y + h - 0.72, body, fontsize=10.5, va="top", linespacing=1.6, color=color)

    def arrow(a, b):
        ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, color="black", lw=1.3))

    box(0.15, 2.5, 2.3, 1.5, "Web sources", "OpenAlex and arXiv APIs\nConference indexes\nPeerRead paper list")
    box(3.0, 2.5, 2.45, 1.5, "Crawlers", "robots.txt, cache\nResume, deduplicate")
    box(6.05, 2.5, 2.5, 1.5, "Mining core", "Link analysis\nRecommenders\nLearning to rank", key=True)
    box(9.15, 2.5, 2.6, 1.5, "Web app", "FastAPI, browser UI\nSQLite library")
    box(3.0, 0.2, 2.45, 1.3, "Conference catalog", "SQLite FTS5 index\nImport into corpus")
    box(6.05, 0.2, 2.5, 1.3, "Experiments", "Hidden citation tests\nBootstrap intervals")
    box(9.15, 0.2, 2.6, 1.3, "Results", "JSON per task\nFigures, report")
    for a, b in (((2.45, 3.25), (3.0, 3.25)), ((5.45, 3.25), (6.05, 3.25)), ((8.55, 3.25), (9.15, 3.25)),
                 ((4.2, 2.5), (4.2, 1.5)), ((5.45, 1.2), (6.3, 2.5)), ((7.3, 2.5), (7.3, 1.5)),
                 ((8.55, 0.85), (9.15, 0.85))):
        arrow(a, b)
    save(fig, "architecture")


def catalog():
    data = load("catalog_results.json")
    conferences = list(dict.fromkeys(c["conference"] for c in data["coverage"]))
    years = sorted({c["year"] for c in data["coverage"]})
    counts = {(c["conference"], c["year"]): c["papers"] for c in data["coverage"]}
    values = np.array([[counts.get((c, y), 0) for y in years] for c in conferences])
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.imshow(values, cmap=BLUES, vmin=0, vmax=values.max() * 1.1, aspect="auto")
    for i in range(len(conferences)):
        for j in range(len(years)):
            ax.text(j, i, f"{values[i, j]:,}", ha="center", va="center", fontsize=12,
                    color="white" if values[i, j] > 0.45 * values.max() else "black")
    ax.set_xticks(range(len(years)), years)
    ax.set_yticks(range(len(conferences)), conferences)
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)
    save(fig, "catalog")


if __name__ == "__main__":
    architecture()
    catalog()
    network()
    print("figures written to", OUT)
