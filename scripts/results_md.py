"""Write RESULTS.md, the evaluation summary that the report links to, from the saved result files.
Run: uv run python -m scripts.results_md"""
import json
from pathlib import Path

from researchlens.evaluation import METHODS, TEST_FILES, results_table

ROOT = Path(__file__).resolve().parents[1]
SUITES = ("test1", "test2", "test3")


def load(name):
    return json.loads((ROOT / "artifacts" / name).read_text())


def f3(x):
    return f"{x:.3f}"


def number(x, sign=False):
    """Three decimals with a real minus sign; a value that rounds to zero is 0.000."""
    text = f"{x:+.3f}" if sign else f"{x:.3f}"
    return "0.000" if float(text) == 0 else text.replace("-", "\u2212")


def span(d):
    """Mean difference and 95% interval; bold when the interval excludes zero."""
    low, high = d["ci95"]
    text = f"{number(d['mean'], sign=True)} [{number(low)}, {number(high)}]"
    return f"**{text}**" if low > 0 or high < 0 else text


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def source(*names):
    return "Source: " + ", ".join(f"[{n}](artifacts/{n})" for n in names) + "."


def main_results():
    latency = load("latency_recommend.json")["summary"]
    table_rows = results_table(ROOT / "artifacts")
    rows = []
    for r in table_rows:
        cells = [f3(v) for pair in zip(r["ndcg"], r["hit"]) for v in pair]
        ms = f"{latency[r['method']]['p50_ms']:.1f}" if r["method"] in latency else "n/a"
        rows.append([r["label"], *cells, ms])
    header = ["Method", "Test 1 nDCG@10", "Hit@10", "Test 2 nDCG@10", "Hit@10", "Test 3 nDCG@10", "Hit@10",
              "Median ms"]
    precision = [[r["label"], *(f3(v) for pair in zip(r["precision"], r["map"]) for v in pair)] for r in table_rows]
    return [
        "## Main results",
        "Test 1 keeps the papers up to 2020 and hides a third of the references of 219 later papers (826 hidden). "
        "Test 2 predicts the papers 250 authors cite for the first time after 2020 (1,899 targets). Test 3 hides "
        "442 random citation links of 120 papers. Every method ranks through the recommend() function of the app. "
        "The time is the median per request, warm, in the server process.",
        table(header, rows),
        "Precision@10 is the share of the ten suggestions that are hidden papers. MAP@10 averages, over tasks, the "
        "precision at each hit in the top ten divided by the number of hidden papers.",
        table(["Method", "Test 1 P@10", "MAP@10", "Test 2 P@10", "MAP@10", "Test 3 P@10", "MAP@10"], precision),
        source(*TEST_FILES, "latency_recommend.json"),
    ]


def paired():
    tests = [load(name)["paired"] for name in TEST_FILES]
    labels = (("Random walk \u2212 cocitation", "walk_minus_cocitation"),
              ("Cocitation \u2212 PPR", "cocitation_minus_ppr"),
              ("Cocitation \u2212 content", "cocitation_minus_content"),
              ("Rank fusion \u2212 hybrid", "fusion_minus_hybrid"),
              ("Rank fusion \u2212 cocitation", "fusion_minus_cocitation"),
              ("Learning to rank \u2212 random walk", "ltr_minus_walk"),
              ("Learning to rank \u2212 rank fusion", "ltr_minus_fusion"))
    rows = [[label, *(span(t[key]) for t in tests)] for label, key in labels]
    return [
        "## Paired differences",
        "Differences in nDCG@10 on the same tasks, with 95% paired bootstrap intervals (2,000 samples, seed 42). "
        "Bold intervals exclude zero.",
        table(["Comparison", "Test 1", "Test 2", "Test 3"], rows),
        source(*TEST_FILES),
    ]


def cut_years():
    names = {2020: "temporal_recovery.json", 2021: "temporal_recovery_2021.json", 2022: "temporal_recovery_2022.json"}
    cuts = {year: load(name) for year, name in names.items()}
    rows = [["Tasks", *(c["tasks"] for c in cuts.values())],
            ["Hidden references", *(c["hidden_edges"] for c in cuts.values())],
            ["Papers, edges in the cut graph",
             *(f"{c['historical_papers']:,}, {c['historical_edges']:,}" for c in cuts.values())]]
    rows += [[METHODS[m], *(f3(c["summary"][m]["ndcg"]) for c in cuts.values())]
             for m in ("cocitation", "walk", "fusion", "ltr")]
    rows += [[label, *(span(c["paired"][key]) for c in cuts.values())]
             for label, key in (("Random walk \u2212 cocitation", "walk_minus_cocitation"),
                                ("Learning to rank \u2212 random walk", "ltr_minus_walk"),
                                ("Learning to rank \u2212 rank fusion", "ltr_minus_fusion"))]
    return ["## Test 1 at three cut years", "nDCG@10 and paired differences.",
            table(["", *map(str, cuts)], rows), source(*names.values())]


def learners():
    labels = {"logistic": "Logistic regression", "hgb_no_ranks": "Gradient boosting, raw signals",
              "hgb_no_embedding": "Gradient boosting, no embedding signals",
              "hgb": "Gradient boosting, raw signals and ranks (app)", "xgb": "XGBoost classifier",
              "xgb_rank": "XGBoost, ranking objective"}
    result = load("ltr_learners.json")["learners"]
    rows = [[label, f3(result[k]["validation_ndcg"]), *(f3(result[k]["test"][s]["ndcg"]) for s in SUITES)]
            for k, label in labels.items()]
    rows += [[f"{labels[k]} \u2212 app model", "", *(span(result[k]["test"][s]["minus_hgb"]) for s in SUITES)]
             for k in ("hgb_no_embedding", "xgb", "xgb_rank", "logistic")]
    return ["## Learners for the learning to rank model",
            "Same candidates, signals and 2,081 training tasks. Validation uses the 219 tasks of cut year 2018.",
            table(["Learner", "Validation", "Test 1", "Test 2", "Test 3"], rows), source("ltr_learners.json")]


def walks():
    result = load("walk_selection.json")
    names = {"cocitation": "Cocitation", "p3": "P3", "rp3beta": "RP3beta", "salsa": "Personalized SALSA",
             "ease": "EASE", "ials": "iALS"}
    options = {"beta": "beta", "restart": "restart", "lam": "lambda", "half_life": "half life", "factors": "factors",
               "reg": "lambda"}

    def label(setting):
        extra = ", ".join(f"{options[k]} {v}" for k, v in setting["options"].items())
        return names[setting["method"]] + (f", {extra}" if extra else "")

    rows = [[label(s), f3(s["validation"]), *(f3(s[t]) for t in SUITES)] for s in result["settings"]]
    gains = [["Chosen walk \u2212 cocitation", *(span(result["chosen_minus_cocitation"][t]) for t in SUITES)]]
    return ["## Choosing the walk",
            "Random walks (P3, RP3beta, personalized SALSA), a linear item model (EASE) and matrix factorization (iALS) "
            "on the citation graph, where a citing paper is a user and the papers it cites are its items. Each "
            "setting ranks every candidate it scores above zero. The choice uses only the "
            f"{result['validation_tasks']} validation tasks of cut year 2018.",
            table(["Setting", "Validation", "Test 1", "Test 2", "Test 3"], rows),
            table(["Difference in nDCG@10", "Test 1", "Test 2", "Test 3"], gains), source("walk_selection.json")]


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
            row("Learning to rank", 20, {s: text20["baselines"][s]["ltr_pool"] for s in SUITES},
                f"{latency['ltr']['p50_ms']:.0f} ms"),
            row("SLM Qwen2.5 0.5B", 20, slm(slm20, "0.5b")["suites"], seconds(slm(slm20, "0.5b"))),
            row("SLM Qwen2.5 1.5B", 20, slm(slm20, "1.5b")["suites"], seconds(slm(slm20, "1.5b"))),
            row("LLM GLM 5.3 Flash, text only", 20, text20["suites"], seconds(text20)),
            row("LLM GLM 5.3 Flash, with citation evidence", 20, graph20["suites"], seconds(graph20)),
            row("Learning to rank", 100, {s: graph100["baselines"][s]["ltr_pool"] for s in SUITES},
                f"{latency['ltr']['p50_ms']:.0f} ms"),
            row("SLM Qwen2.5 0.5B", 100, slm(slm100, "0.5b")["suites"], seconds(slm(slm100, "0.5b"))),
            row("SLM Qwen2.5 1.5B", 100, slm(slm100, "1.5b")["suites"], seconds(slm(slm100, "1.5b"))),
            row("LLM GLM 5.3 Flash, with citation evidence", 100, graph100["suites"], seconds(graph100))]
    gaps = [["LLM text only (20) \u2212 learning to rank", *(span(text20["suites"][s]["minus_ltr_pool"]) for s in SUITES)],
            ["LLM with citation evidence (20) \u2212 learning to rank",
             *(span(graph20["suites"][s]["minus_ltr_pool"]) for s in SUITES)],
            ["LLM with citation evidence (100) \u2212 learning to rank",
             *(span(graph100["suites"][s]["minus_ltr_pool"]) for s in SUITES)]]
    return ["## Language models as rankers",
            "Every ranker reorders the same candidates, the first 20 or 100 papers of rank fusion. The rule, fixed "
            "before the runs: a language model wins if its gain over learning to rank has an interval above zero "
            "in at least two of the three tests. None did.",
            table(["Ranker", "Candidates", "Test 1", "Test 2", "Test 3", "Median time"], rows),
            table(["Difference in nDCG@10", "Test 1", "Test 2", "Test 3"], gaps),
            source("slm_ranker.json", "slm_ranker_pool100.json", "llm_ranker.json", "llm_ranker_graph.json",
                   "llm_ranker_graph_pool100.json")]


def opinion_and_search():
    results = load("results.json")
    opinion = {s["method"]: s for s in results["opinion"]["summary"]}
    names = {"majority": "Majority label", "aspect_lexicon": "Aspect rules, our lexicon",
             "aspect_lexicon_hu_liu": "Aspect rules, Hu and Liu lexicon", "tfidf_logreg": "TF-IDF + logistic regression"}
    rows = [[label, f3(opinion[k]["macro_f1"]), "[{:.3f}, {:.3f}]".format(*opinion[k]["macro_f1_ci95"]),
             f3(opinion[k]["accuracy"])] for k, label in names.items()]
    search = {s["method"]: s for s in results["retrieval"]["summary"]}
    search_rows = [[label, f3(search[k]["ndcg_at_10"]), "[{:.3f}, {:.3f}]".format(*search[k]["ndcg_at_10_ci95"]),
                    f3(search[k]["map"]), f"{search[k]['latency_ms']:.1f}"]
                   for k, label in (("tfidf", "TF-IDF"), ("bm25", "BM25"), ("embedding", "Embedding"),
                                    ("bm25_embedding", "BM25 + embedding, merged"))]
    paired_search = results["retrieval"]["paired_ndcg_at_10"]
    prefix = results["retrieval"]["query_prefix_train_ndcg_at_10"]
    diversity = [[METHODS[r["method"]], f"{r['weight']:g}", f3(r["ndcg"]),
                  span(r["minus_no_mmr"]) if r["weight"] else "", f3(r["diversity"]), f"{100 * r['coverage']:.2f}%"]
                 for r in load("random_split.json")["diversity"]]
    lexicons = results["opinion"]["lexicon_dev_macro_f1"]
    sizes = results["opinion"]["split_sizes"]
    rating = results["opinion"]["rating"]
    by = {s["method"]: s for s in rating["summary"]}
    rating_rows = [[label, f3(by[k]["rmse"]), "[{:.3f}, {:.3f}]".format(*by[k]["rmse_ci95"]), f3(by[k]["mae"])]
                   for k, label in (("train_mean", "Mean training score"),
                                    ("tfidf_ridge", f"TF-IDF + ridge regression, penalty {rating['alpha']:g}"))]
    return ["## Opinion mining of peer reviews",
            f"PeerRead ICLR 2017 reviews, {sizes['train']:,} training, {sizes['dev']} development and {sizes['test']} "
            "test, split by paper. Labels from the reviewer's score: up to 4 critical, 5 or 6 mixed, from 7 positive. "
            f"Intervals come from a bootstrap over test papers. Development macro F1 of the classifier: "
            f"{f3(results['opinion']['dev_macro_f1'])}; of the aspect rules, {f3(lexicons['ours'])} with our lexicon "
            f"and {f3(lexicons['hu_liu'])} with the lexicon of Hu and Liu (2004).",
            table(["Method", "Macro F1", "95% interval", "Accuracy"], rows),
            "## Reviewer score from the review text",
            "The RMSE of the proposal, on the reviewer's score from 1 to 10. The penalty was chosen on the development "
            f"reviews, where it reached RMSE {f3(rating['dev_rmse'][str(rating['alpha'])])}. Ridge minus mean, RMSE: "
            f"{span(rating['ridge_minus_mean_rmse'])}.",
            table(["Method", "RMSE", "95% interval", "MAE"], rating_rows),
            "## Diversity on Test 3",
            "MMR reranks the best 150 papers; diversity is one minus the mean TF-IDF cosine between the ten papers of a "
            "list, and coverage the share of the corpus in at least one top ten.",
            table(["Ranker", "MMR weight", "nDCG@10", "Change from no MMR", "Diversity", "Corpus coverage"], diversity),
            "## Search check on SciFact",
            "300 test claims over 5,183 abstracts. The embedding is bge-small-en-v1.5 on the title and abstract; the "
            "merged search fuses its 100 closest documents with the 100 best by BM25 (reciprocal rank fusion, k = 60). "
            f"Embedding minus BM25: {span(paired_search['embedding_minus_bm25'])}. Merged minus BM25: "
            f"{span(paired_search['merged_minus_bm25'])}. Merged minus embedding: "
            f"{span(paired_search['merged_minus_embedding'])}. Queries are embedded as they are: on the "
            f"{prefix['claims']} train claims, nDCG@10 is {f3(prefix['none'])} without the prefix of the model card "
            f"and {f3(prefix['model_card'])} with it.",
            table(["Scoring", "nDCG@10", "95% interval", "MAP", "ms per query"], search_rows),
            source("results.json", "review_predictions.jsonl", "retrieval_per_query.jsonl", "random_split.json")]


def collection():
    g, catalog, robots = load("results.json")["graph"], load("catalog_results.json"), load("robots_audit.json")
    rows = [["Papers in the corpus", f"{g['papers']:,}"], ["With an abstract", f"{g['abstracts']:,}"],
            ["Citation links inside the corpus", f"{g['edges']:,}"], ["Papers without an internal link", g["isolates"]],
            ["PeerRead papers among them", g["isolated_sources"].get("PeerRead", 0)],
            ["Largest weakly connected component", f"{g['largest_component']:,}"],
            ["Louvain communities, modularity", f"{g['communities']}, {f3(g['modularity'])}"],
            ["Spearman, PageRank and citations inside the corpus", f3(g["pagerank_indegree_spearman"])],
            ["Spearman, PageRank and OpenAlex citation counts", f3(g["pagerank_external_citations_spearman"])],
            ["Conference catalog papers, with an abstract", f"{catalog['papers']:,}, {catalog['abstracts']:,}"],
            ["Catalog search, median and 95th percentile ms",
             f"{catalog['latency']['p50_ms']:.1f}, {catalog['latency']['p95_ms']:.1f}"],
            ["Catalog URLs checked against robots.txt, disallowed", f"{robots['urls']}, {len(robots['disallowed'])}"]]
    communities = [[c["size"], ", ".join(c["terms"]), c["central"]["title"].replace(" - ", ": ")]
                   for c in g["community_summaries"]]
    leaders = [[i, f"{h['title']} ({h['year']})", f"{a['title']} ({a['year']})"]
               for i, (h, a) in enumerate(zip(g["hubs"], g["authorities"]), 1)]
    return ["## Collection and citation graph", table(["Measure", "Value"], rows),
            "## Largest communities",
            "Louvain uses the links only. Each community is named afterwards by the four terms with the highest mean "
            "TF-IDF weight over its papers.",
            table(["Papers", "Terms", "Paper with the highest PageRank"], communities),
            "## HITS hubs and authorities", table(["Rank", "Hub", "Authority"], leaders),
            source("results.json", "catalog_results.json", "robots_audit.json")]


def arxiv():
    crawl, side = load("arxiv_crawl.json"), load("temporal_recovery_arxiv.json")
    check, missing = crawl["check_set"], crawl["without_abstract"]
    rows = [["Corpus papers searched by title", f"{crawl['searched']:,}"],
            ["Check set: papers with a known arXiv identifier, matched, right identifier",
             f"{check['papers']}, {check['matched']}, {check['correct']}"],
            ["Check set precision, recall", f"{f3(check['precision'])}, {f3(check['recall'])}"],
            ["Papers without an abstract, found on arXiv, abstracts filled",
             f"{missing['papers']}, {missing['matched']}, {missing['abstracts_filled']}"],
            ["Not found: no result, only other titles, same title by other authors",
             f"{missing['no_result']}, {missing['other_titles']}, {missing['same_title_other_authors']}"],
            ["Most common primary categories",
             ", ".join(f"{k} {v}" for k, v in list(crawl["primary_categories"].items())[:5])]]
    base = load("temporal_recovery.json")["summary"]
    side_rows = [[label, f3(base[m]["ndcg"]), f3(side["summary"][m]["ndcg"]), span(side["arxiv_minus_snapshot"][m])]
                 for m, label in METHODS.items()]
    return ["## arXiv crawl",
            "Title phrase search in the arXiv API, five seconds between requests. A result counts only when the "
            "normalized titles are equal and the author lists share an author, with the same first initial and "
            "surname. The app shows the abstracts; the rankers in the tables above use the snapshot text.",
            table(["Measure", "Value"], rows),
            f"Test 1 again with the arXiv abstracts filled in ({side['abstracts_filled']} papers), nDCG@10. The "
            "embedding vectors and the trained learning to rank model stay as they are.",
            table(["Method", "Snapshot", "With arXiv abstracts", "Difference"], side_rows),
            source("arxiv_crawl.json", "temporal_recovery_arxiv.json")]


def render():
    sha = load("results.json")["corpus_sha256"]
    parts = ["# ResearchLens evaluation results",
             "Every number below is read from a result file in [artifacts/](artifacts/) by `scripts/results_md.py`. "
             "The files hold the per task rows behind each mean. `make evaluate` reruns the experiments, "
             f"`make results` rewrites this page. Corpus snapshot SHA-256: `{sha}`.",
             *main_results(), *paired(), *walks(), *cut_years(), *learners(), *rankers(), *opinion_and_search(),
             *collection(), *arxiv()]
    return "\n\n".join(parts) + "\n"


def main():
    (ROOT / "RESULTS.md").write_text(render())


if __name__ == "__main__":
    main()
