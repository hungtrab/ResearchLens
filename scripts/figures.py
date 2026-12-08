"""Report and slide figures, drawn only from saved artifacts.

House style from figures4papers (github.com/ChenLiu-1996/figures4papers): a sans font, no top or right spines,
frameless legends, blue for the learned models, red for baselines, neutral gray for reference, vector PDF plus a
300 dpi PNG. Figures carry no titles; the LaTeX captions say what they show.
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

from researchlens.evaluation import METHODS, TESTS, results_table
from researchlens.mining import MiningEngine

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/figures"
PALETTE = {"blue_main": "#0F4D92", "blue_secondary": "#3775BA", "green_1": "#DDF3DE", "green_2": "#AADCA9",
           "green_3": "#8BCF8B", "red_1": "#F6CFCB", "red_2": "#E9A6A1", "red_strong": "#B64342",
           "neutral": "#CFCECE", "gray": "#767676", "dark": "#272727", "teal": "#42949E", "violet": "#9A4D8E"}
BLUES = LinearSegmentedColormap.from_list("blues", ["#FFFFFF", PALETTE["blue_secondary"], PALETTE["blue_main"]])
plt.rcParams.update({"font.family": ["Liberation Sans", "DejaVu Sans"], "font.size": 15,
                     "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": 2,
                     "legend.frameon": False, "pdf.fonttype": 42, "svg.fonttype": "none"})
SUITES = ("test1", "test2", "test3")
# Each method's class: 0 single signal, 1 fixed combination, 2 learned ranking.
GROUP = {"popular": 0, "content": 0, "ppr": 0, "cocitation": 0, "walk": 0, "hybrid": 1, "fusion": 1, "ltr": 2}
CLASSES = (("Single signal", "#8DB4DE"), ("Fixed combination", PALETTE["blue_secondary"]),
           ("Learned ranking", PALETTE["blue_main"]))


def load(name):
    return json.loads((ROOT / "artifacts" / name).read_text())


def save(fig, name, rect=(0, 0, 1, 1)):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=1, rect=rect)
    fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})
    fig.savefig(OUT / f"{name}.png", dpi=300)
    plt.close(fig)


def bars(ax, labels, values, colors, fmt="{:.3f}", errors=None, fontsize=12):
    x = np.arange(len(values))
    ax.bar(x, values, color=colors, edgecolor="black", linewidth=1.5, width=0.7)
    if errors is not None:
        low, high = np.array(errors).T
        ax.errorbar(x, values, yerr=[np.array(values) - low, high - np.array(values)], fmt="none", ecolor="black",
                    capsize=4, lw=1.5)
    tops = np.array(errors)[:, 1] if errors is not None else np.array(values)
    for i, v in enumerate(values):
        ax.text(i, tops[i] + 0.012 * max(tops), fmt.format(v), ha="center", va="bottom", fontsize=fontsize)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, max(tops) * 1.18)


def panels(name, columns):
    """nDCG@10 of every method, one panel per column, with the same method order and colors in every panel.
    Only cocitation, the random walk and learning to rank carry their value."""
    fig, axes = plt.subplots(1, len(columns), figsize=(3.9 * len(columns) + 2.6, 4.6), sharey=True)
    y = np.arange(len(METHODS))[::-1]
    for ax, (title, values) in zip(axes, columns):
        scores = [values[m] for m in METHODS]
        ax.barh(y, scores, height=0.72, color=[CLASSES[GROUP[m]][1] for m in METHODS])
        for yy, m, v in zip(y, METHODS, scores):
            if m in ("cocitation", "walk", "ltr"):
                ax.text(v + 0.007, yy, f"{v:.3f}", va="center", fontsize=12, color=PALETTE["dark"])
        ax.set_title(title, fontsize=14)
        ax.set_xlim(0, 0.37)
        ax.set_xticks([0, 0.1, 0.2, 0.3])
        ax.set_xlabel("nDCG@10")
        ax.tick_params(axis="y", length=0)
    axes[0].set_yticks(y, list(METHODS.values()), fontsize=13)
    handles = [plt.Rectangle((0, 0), 1, 1, color=color) for _, color in CLASSES]
    fig.legend(handles, [label for label, _ in CLASSES], loc="lower center", ncol=3, fontsize=13)
    save(fig, name, rect=(0, 0.07, 1, 1))


def results():
    """The eight methods on the three tests."""
    rows = results_table(ROOT / "artifacts")
    panels("results", [(test, {r["method"]: r["ndcg"][i] for r in rows}) for i, test in enumerate(TESTS)])


def cut_years():
    """Test 1 repeated with the graph cut at 2020, 2021 and 2022."""
    names = {2020: "temporal_recovery.json", 2021: "temporal_recovery_2021.json", 2022: "temporal_recovery_2022.json"}
    panels("cut_years", [(f"Cut at {year}", {m: v["ndcg"] for m, v in load(name)["summary"].items()})
                         for year, name in names.items()])


def cost():
    """Mean nDCG@10 over the three suites against the median time per request (log scale)."""
    latency = load("latency_recommend.json")["summary"]
    slm20, text20, graph20 = load("slm_ranker.json"), load("llm_ranker.json"), load("llm_ranker_graph.json")
    slm100, graph100 = load("slm_ranker_pool100.json"), load("llm_ranker_graph_pool100.json")
    mean = lambda per_suite, key=None: np.mean([(per_suite[s][key] if key else per_suite[s])["ndcg"] for s in SUITES])
    model = lambda result, size: next(m for n, m in result["models"].items() if f"-{size}-" in n)
    points = [("Fusion", latency["fusion"]["p50_ms"] / 1000, mean(text20["baselines"], "fusion"), PALETTE["gray"]),
              ("Learning to rank (20)", latency["ltr"]["p50_ms"] / 1000, mean(text20["baselines"], "ltr_pool"),
               PALETTE["blue_main"]),
              ("Learning to rank (100)", latency["ltr"]["p50_ms"] / 1000,
               mean(graph100["baselines"], "ltr_pool"), PALETTE["blue_main"])]
    for size, label in (("0.5b", "SLM 0.5B"), ("1.5b", "SLM 1.5B")):
        for result, pool in ((slm20, 20), (slm100, 100)):
            m = model(result, size)
            points.append((f"{label} ({pool})", m["seconds_per_request"]["p50"], mean(m["suites"]), PALETTE["red_strong"]))
    for result, label in ((text20, "LLM, text only (20)"), (graph20, "LLM, with citations (20)"),
                          (graph100, "LLM, with citations (100)")):
        points.append((label, result["seconds_per_request"]["p50"], mean(result["suites"]), PALETTE["teal"]))
    fig, ax = plt.subplots(figsize=(10, 5))
    offsets = {"Learning to rank (100)": (8, 6), "Learning to rank (20)": (8, -16), "Fusion": (8, -4),
               "LLM, with citations (100)": (-185, 6), "LLM, with citations (20)": (12, -5),
               "LLM, text only (20)": (-30, -24)}
    for label, seconds, value, color in points:
        ax.scatter(seconds, value, s=140, color=color, edgecolor="black", linewidth=1.2, zorder=3)
        ax.annotate(label, (seconds, value), xytext=offsets.get(label, (8, 4)), textcoords="offset points", fontsize=11)
    ax.set_xscale("log")
    ax.set_xlabel("Median seconds per request (log scale)")
    ax.set_ylabel("Mean nDCG@10, three tests")
    ax.set_xlim(0.01, 5000)
    ax.set_ylim(0, 0.28)
    save(fig, "cost")


def retrieval_and_reviews(results):
    search = {r["method"]: r for r in results["retrieval"]["summary"]}
    order = ("tfidf", "bm25", "embedding", "bm25_embedding")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), gridspec_kw={"width_ratios": [1.3, 1.5]})
    bars(axes[0], ["TF-IDF", "BM25", "Embedding", "BM25 +\nembedding"], [search[m]["ndcg_at_10"] for m in order],
         [PALETTE["red_2"], PALETTE["red_strong"], PALETTE["teal"], PALETTE["blue_main"]],
         errors=[search[m]["ndcg_at_10_ci95"] for m in order], fontsize=11)
    axes[0].set_ylabel("nDCG@10")
    axes[0].set_xlabel("SciFact, 300 test queries", labelpad=8)
    opinion = {r["method"]: r for r in results["opinion"]["summary"]}
    order = ("majority", "aspect_lexicon", "aspect_lexicon_hu_liu", "tfidf_logreg")
    bars(axes[1], ["Majority\nlabel", "Aspect rules,\nour words", "Aspect rules,\nHu and Liu", "TF-IDF +\nlogistic\nregression"],
         [opinion[m]["macro_f1"] for m in order],
         [PALETTE["neutral"], PALETTE["red_2"], PALETTE["red_strong"], PALETTE["blue_main"]],
         errors=[opinion[m]["macro_f1_ci95"] for m in order])
    axes[1].set_ylabel("Macro F1")
    axes[1].set_xlabel("PeerRead ICLR 2017, 115 test reviews", labelpad=8)
    save(fig, "retrieval_reviews")
    fig, ax = plt.subplots(figsize=(6.4, 5))
    matrix = np.array(opinion["tfidf_logreg"]["confusion_matrix"])
    image = ax.imshow(matrix, cmap=BLUES, vmin=0)
    labels = results["opinion"]["labels"]
    ax.set_xticks(range(3), labels)
    ax.set_yticks(range(3), labels)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Label from the review score")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(matrix[i, j]), ha="center", va="center", fontsize=18,
                    color="white" if matrix[i, j] > matrix.max() / 2 else "black")
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.colorbar(image, ax=ax, label="Test reviews")
    save(fig, "confusion")


def corpus(results):
    topics = results["graph"]["topics"]
    short = {"peer review": "PeerRead additions"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), gridspec_kw={"width_ratios": [1.2, 1]})
    axes[0].barh(range(len(topics)), list(topics.values()), color=PALETTE["blue_secondary"], edgecolor="black",
                 linewidth=1.2)
    axes[0].set_yticks(range(len(topics)), [short.get(t, t.capitalize()) for t in topics], fontsize=12)
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Papers, by first collection query")
    years = {int(y): v for y, v in results["graph"]["years"].items() if int(y) >= 2000}
    axes[1].bar(list(years), list(years.values()), color=PALETTE["blue_secondary"], edgecolor="black", linewidth=0.8,
                width=0.8)
    axes[1].set_xlabel("Publication year")
    axes[1].set_ylabel("Papers")
    save(fig, "corpus")


def network():
    papers = [json.loads(x) for x in (ROOT / "data/papers.jsonl").open(encoding="utf8") if x.strip()]
    engine = MiningEngine(papers)
    ids = sorted(engine.ids, key=lambda p: -engine.pagerank[p])[:160]
    graph = engine.graph.subgraph(ids)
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

    box(0.15, 2.5, 2.3, 1.5, "Web sources", "OpenAlex and arXiv APIs\nConference websites\nPeerRead reviews")
    box(3.0, 2.5, 2.45, 1.5, "Crawlers", "robots.txt, cache\nResume, deduplicate")
    box(6.05, 2.5, 2.5, 1.5, "Mining core", "Link analysis\nRecommenders\nOpinion mining", key=True)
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
    metrics = load("results.json")
    results()
    cut_years()
    cost()
    retrieval_and_reviews(metrics)
    corpus(metrics)
    architecture()
    catalog()
    network()
    print("figures written to", OUT)
