"""Write RESULTS.md, the evaluation summary that the report links to, from the saved result files.
Run: uv run python -m scripts.results_md"""
import json
from pathlib import Path

from researchlens.evaluation import METHODS, results_table

ROOT = Path(__file__).resolve().parents[1]
SUITES = ("E2", "E2b", "E3")


def load(name):
    return json.loads((ROOT / "artifacts" / name).read_text())


def f3(x):
    return f"{x:.3f}"


def span(d):
    """Mean difference and 95% interval; bold when the interval excludes zero."""
    low, high = d["ci95"]
    text = f"{d['mean']:+.3f} [{low:.3f}, {high:.3f}]".replace("-", "\u2212")
    return f"**{text}**" if low > 0 or high < 0 else text


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def source(*names):
    return "Source: " + ", ".join(f"[{n}](artifacts/{n})" for n in names) + "."


def main_results():
    latency = load("latency_recommend.json")["summary"]
    rows = []
    for r in results_table(ROOT / "artifacts"):
        cells = [f3(v) for pair in zip(r["ndcg"], r["hit"]) for v in pair]
        ms = f"{latency[r['method']]['p50_ms']:.1f}" if r["method"] in latency else "n/a"
        rows.append([r["label"], *cells, ms])
    header = ["Method", "Test 1 nDCG@10", "Hit@10", "Test 2 nDCG@10", "Hit@10", "Test 3 nDCG@10", "Hit@10",
              "Median ms"]
    return [
        "## Main results",
        "Test 1 keeps the papers up to 2020 and hides a third of the references of 219 later papers (826 hidden). "
        "Test 2 predicts the papers 250 authors cite for the first time after 2020 (1,899 targets). Test 3 hides "
        "442 random citation links of 120 papers. The time is the median per request, warm, in the server process.",
        table(header, rows),
        source("temporal_recovery.json", "author_next.json", "holdout_fusion.json", "decision_model.json",
               "decision_query_model.json", "latency_recommend.json"),
    ]


def paired():
    temporal, author, holdout = load("temporal_recovery.json"), load("author_next.json"), load("holdout_fusion.json")
    model, topic = load("decision_model.json")["test"], load("decision_query_model.json")["test"]
    rows = [
        ["Rank fusion \u2212 hybrid", span(temporal["paired_fusion_minus_hybrid"]),
         span(author["paired_fusion_minus_hybrid"]), span(holdout["paired"]["fusion_minus_hybrid"])],
        ["Rank fusion \u2212 cocitation", span(temporal["paired_fusion_minus_cocitation"]),
         span(author["paired_fusion_minus_cocitation"]), span(holdout["paired"]["fusion_minus_cocitation"])],
        ["Decision model \u2212 rank fusion", *(span(model[s]["minus_fusion"]) for s in SUITES)],
        ["Decision model + topic \u2212 rank fusion", *(span(topic[s]["minus_fusion"]) for s in SUITES)],
        ["Cocitation \u2212 PPR", span(temporal["paired_cocitation_minus_ppr"]), "", ""],
        ["Cocitation \u2212 text similarity", "", span(author["paired_cocitation_minus_content"]), ""],
    ]
    return [
        "## Paired differences",
        "Differences in nDCG@10 on the same tasks, with 95% paired bootstrap intervals (2,000 samples, seed 42). "
        "Bold intervals exclude zero.",
        table(["Comparison", "Test 1", "Test 2", "Test 3"], rows),
        source("temporal_recovery.json", "author_next.json", "holdout_fusion.json", "decision_model.json",
               "decision_query_model.json"),
    ]


def cut_years():
    names = {2020: "temporal_recovery.json", 2021: "temporal_recovery_2021.json", 2022: "temporal_recovery_2022.json"}
    cuts = {year: load(name) for year, name in names.items()}
    rows = [["Tasks", *(c["tasks"] for c in cuts.values())],
            ["Hidden references", *(c["hidden_edges"] for c in cuts.values())],
            ["Papers, edges in the cut graph",
             *(f"{c['historical_papers']:,}, {c['historical_edges']:,}" for c in cuts.values())]]
    rows += [[METHODS[m], *(f3(c["summary"][m]["ndcg"]) for c in cuts.values())]
             for m in ("cocitation", "hybrid", "fusion", "decision", "decision_topic")]
    rows += [[label, *(span(c[f"paired_{key}"]) for c in cuts.values())]
             for label, key in (("Rank fusion \u2212 hybrid", "fusion_minus_hybrid"),
                                ("Rank fusion \u2212 cocitation", "fusion_minus_cocitation"),
                                ("Decision model \u2212 rank fusion", "decision_minus_fusion"),
                                ("Decision model + topic \u2212 rank fusion", "decision_topic_minus_fusion"))]
    return ["## Test 1 at three cut years", "nDCG@10 and paired differences.",
            table(["", *map(str, cuts)], rows), source(*names.values())]


def learners():
    labels = {"logistic": "Logistic regression", "hgb_no_ranks": "Gradient boosting, raw signals",
              "hgb": "Gradient boosting, raw signals and ranks (app)", "xgb": "XGBoost classifier",
              "xgb_rank": "XGBoost, ranking objective"}
    result = load("decision_learners.json")["learners"]
    rows = [[label, f3(result[k]["validation_ndcg"]), *(f3(result[k]["test"][s]["ndcg"]) for s in SUITES)]
            for k, label in labels.items()]
    rows += [[f"{labels[k]} \u2212 app model", "", *(span(result[k]["test"][s]["minus_hgb"]) for s in SUITES)]
             for k in ("xgb", "xgb_rank", "logistic")]
    return ["## Learners for the decision model",
            "Same candidates, signals and 2,081 training tasks. Validation uses the 219 tasks of cut year 2018.",
            table(["Learner", "Validation", "Test 1", "Test 2", "Test 3"], rows), source("decision_learners.json")]


def rankers():
    latency = load("latency_recommend.json")["summary"]
    text20, graph20, graph100 = load("llm_ranker.json"), load("llm_ranker_graph.json"), load("llm_ranker_graph_pool100.json")
    slm20, slm100 = load("slm_ranker.json"), load("slm_ranker_pool100.json")

    def slm(result, size):
        return next(m for name, m in result["models"].items() if f"-{size}-" in name)

    def row(label, size, per_suite, time):
        return [label, size, *(f3(per_suite[s]["ndcg"]) for s in SUITES), time]

    def seconds(result):
        return f"{result['seconds_per_request']['p50']:.2f} s"

    rows = [row("Rank fusion order", 20, {s: text20["baselines"][s]["fusion"] for s in SUITES},
                f"{latency['fusion']['p50_ms']:.0f} ms"),
            row("Decision model", 20, {s: text20["baselines"][s]["decision_pool"] for s in SUITES},
                f"{latency['decision']['p50_ms']:.0f} ms"),
            row("SLM Qwen2.5 0.5B", 20, slm(slm20, "0.5b")["suites"], seconds(slm(slm20, "0.5b"))),
            row("SLM Qwen2.5 1.5B", 20, slm(slm20, "1.5b")["suites"], seconds(slm(slm20, "1.5b"))),
            row("LLM GLM 5.3 Flash, text only", 20, text20["suites"], seconds(text20)),
            row("LLM GLM 5.3 Flash + graph RAG", 20, graph20["suites"], seconds(graph20)),
            row("Decision model", 100, {s: graph100["baselines"][s]["decision_pool"] for s in SUITES},
                f"{latency['decision']['p50_ms']:.0f} ms"),
            row("SLM Qwen2.5 0.5B", 100, slm(slm100, "0.5b")["suites"], seconds(slm(slm100, "0.5b"))),
            row("SLM Qwen2.5 1.5B", 100, slm(slm100, "1.5b")["suites"], seconds(slm(slm100, "1.5b"))),
            row("LLM GLM 5.3 Flash + graph RAG", 100, graph100["suites"], seconds(graph100))]
    gaps = [["LLM text only (20) \u2212 decision model", *(span(text20["suites"][s]["minus_decision_pool"]) for s in SUITES)],
            ["LLM + graph RAG (20) \u2212 decision model",
             *(span(graph20["suites"][s]["minus_decision_pool"]) for s in SUITES)],
            ["LLM + graph RAG (100) \u2212 decision model",
             *(span(graph100["suites"][s]["minus_decision_pool"]) for s in SUITES)]]
    return ["## Language models as rankers",
            "Every ranker reorders the same candidates, the first 20 or 100 papers of rank fusion. The rule, fixed "
            "before the runs: a language model wins if its gain over the decision model has an interval above zero "
            "in at least two of the three tests. None did.",
            table(["Ranker", "Candidates", "Test 1", "Test 2", "Test 3", "Median time"], rows),
            table(["Difference in nDCG@10", "Test 1", "Test 2", "Test 3"], gaps),
            source("slm_ranker.json", "slm_ranker_pool100.json", "llm_ranker.json", "llm_ranker_graph.json",
                   "llm_ranker_graph_pool100.json")]


def opinion_and_search():
    results = load("results.json")
    opinion = {s["method"]: s for s in results["opinion"]["summary"]}
    names = {"majority": "Majority label", "aspect_lexicon": "Aspect lexicon", "tfidf_logreg": "TF-IDF + logistic regression"}
    rows = [[label, f3(opinion[k]["macro_f1"]), "[{:.3f}, {:.3f}]".format(*opinion[k]["macro_f1_ci95"]),
             f3(opinion[k]["accuracy"])] for k, label in names.items()]
    search = {s["method"]: s for s in results["retrieval"]["summary"]}
    search_rows = [[label, f3(search[k]["ndcg_at_10"]), "[{:.3f}, {:.3f}]".format(*search[k]["ndcg_at_10_ci95"]),
                    f3(search[k]["map"])] for k, label in (("bm25", "BM25"), ("tfidf", "TF-IDF"))]
    rec = {s["method"]: s for s in results["recommendation"]["summary"]}
    diversity = [[label, f3(rec[k]["ndcg_at_10"]), f3(rec[k]["diversity"]), f"{100 * rec[k]['catalog_coverage']:.2f}%"]
                 for k, label in (("hybrid", "Hybrid"), ("hybrid_mmr", "Hybrid + MMR, weight 0.15"))]
    sizes = results["opinion"]["split_sizes"]
    return ["## Opinion mining of peer reviews",
            f"PeerRead ICLR 2017 reviews, {sizes['train']:,} training, {sizes['dev']} development and {sizes['test']} "
            "test, split by paper. Labels from the reviewer's score: up to 4 critical, 5 or 6 mixed, from 7 positive. "
            f"Intervals come from a bootstrap over test papers. Development macro F1 of the classifier: "
            f"{f3(results['opinion']['dev_macro_f1'])}.",
            table(["Method", "Macro F1", "95% interval", "Accuracy"], rows),
            "## Diversity on Test 3", table(["Ranker", "nDCG@10", "Diversity", "Corpus coverage"], diversity),
            "## Search check on SciFact", "300 test claims over 5,183 abstracts.",
            table(["Scoring", "nDCG@10", "95% interval", "MAP"], search_rows),
            source("results.json", "review_predictions.jsonl", "retrieval_per_query.jsonl",
                   "recommendation_per_paper.jsonl")]


def collection():
    g, catalog = load("results.json")["graph"], load("catalog_results.json")
    rows = [["Papers in the corpus", f"{g['papers']:,}"], ["With an abstract", f"{g['abstracts']:,}"],
            ["Citation links inside the corpus", f"{g['edges']:,}"], ["Papers without an internal link", g["isolates"]],
            ["Largest weakly connected component", f"{g['largest_component']:,}"],
            ["Louvain communities, modularity", f"{g['communities']}, {f3(g['modularity'])}"],
            ["Spearman, PageRank and citations inside the corpus", f3(g["pagerank_indegree_spearman"])],
            ["Spearman, PageRank and OpenAlex citation counts", f3(g["pagerank_external_citations_spearman"])],
            ["Conference catalog papers, with an abstract", f"{catalog['papers']:,}, {catalog['abstracts']:,}"],
            ["Catalog search, median and 95th percentile ms",
             f"{catalog['latency']['p50_ms']:.1f}, {catalog['latency']['p95_ms']:.1f}"]]
    return ["## Collection and citation graph", table(["Measure", "Value"], rows),
            source("results.json", "catalog_results.json")]


def render():
    sha = load("results.json")["corpus_sha256"]
    parts = ["# ResearchLens evaluation results",
             "Every number below is read from a result file in [artifacts/](artifacts/) by `scripts/results_md.py`. "
             "The files hold the per task rows behind each mean. `make evaluate` reruns the experiments, "
             f"`make results` rewrites this page. Corpus snapshot SHA-256: `{sha}`.",
             *main_results(), *paired(), *cut_years(), *learners(), *rankers(), *opinion_and_search(), *collection()]
    return "\n\n".join(parts) + "\n"


def main():
    (ROOT / "RESULTS.md").write_text(render())


if __name__ == "__main__":
    main()
