"""Write RESULTS.md, the evaluation summary that the report links to, from the saved result files.
Run: uv run python -m scripts.results_md"""
import json
from pathlib import Path

from researchlens.evaluation import METHODS, TEST_FILES, results_table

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
    labels = (("Rank fusion \u2212 hybrid", "fusion_minus_hybrid"),
              ("Rank fusion \u2212 cocitation", "fusion_minus_cocitation"),
              ("Decision model \u2212 rank fusion", "decision_minus_fusion"),
              ("Decision model + topic \u2212 rank fusion", "decision_topic_minus_fusion"),
              ("Cocitation \u2212 PPR", "cocitation_minus_graph"),
              ("Cocitation \u2212 text similarity", "cocitation_minus_content"))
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
             for m in ("cocitation", "hybrid", "fusion", "decision", "decision_topic")]
    rows += [[label, *(span(c["paired"][key]) for c in cuts.values())]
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
                    f3(search[k]["map"]), f"{search[k]['latency_ms']:.1f}"]
                   for k, label in (("tfidf", "TF-IDF"), ("bm25", "BM25"), ("embedding", "Embedding"),
                                    ("bm25_embedding", "BM25 + embedding, merged"))]
    paired_search = results["retrieval"]["paired_ndcg_at_10"]
    prefix = results["retrieval"]["query_prefix_train_ndcg_at_10"]
    rec = {s["method"]: s for s in results["recommendation"]["summary"]}
    diversity = [[label, f3(rec[k]["ndcg_at_10"]), f3(rec[k]["diversity"]), f"{100 * rec[k]['catalog_coverage']:.2f}%"]
                 for k, label in (("hybrid", "Hybrid"), ("hybrid_mmr", "Hybrid + MMR, weight 0.15"))]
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
            f"{f3(results['opinion']['dev_macro_f1'])}.",
            table(["Method", "Macro F1", "95% interval", "Accuracy"], rows),
            "## Reviewer score from the review text",
            "The RMSE of the proposal, on the reviewer's score from 1 to 10. The penalty was chosen on the development "
            f"reviews, where it reached RMSE {f3(rating['dev_rmse'][str(rating['alpha'])])}. Ridge minus mean, RMSE: "
            f"{span(rating['ridge_minus_mean_rmse'])}.",
            table(["Method", "RMSE", "95% interval", "MAE"], rating_rows),
            "## Diversity on Test 3", table(["Ranker", "nDCG@10", "Diversity", "Corpus coverage"], diversity),
            "## Search check on SciFact",
            "300 test claims over 5,183 abstracts. The embedding is bge-small-en-v1.5 on the title and abstract; the "
            "merged search fuses its 100 closest documents with the 100 best by BM25 (reciprocal rank fusion, k = 60). "
            f"Embedding minus BM25: {span(paired_search['embedding_minus_bm25'])}. Merged minus BM25: "
            f"{span(paired_search['merged_minus_bm25'])}. Merged minus embedding: "
            f"{span(paired_search['merged_minus_embedding'])}. Queries are embedded as they are: on the "
            f"{prefix['claims']} train claims, nDCG@10 is {f3(prefix['none'])} without the prefix of the model card "
            f"and {f3(prefix['model_card'])} with it.",
            table(["Scoring", "nDCG@10", "95% interval", "MAP", "ms per query"], search_rows),
            source("results.json", "review_predictions.jsonl", "retrieval_per_query.jsonl",
                   "recommendation_per_paper.jsonl")]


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
            "SPECTER vectors and the trained decision models stay as they are.",
            table(["Method", "Snapshot", "With arXiv abstracts", "Difference"], side_rows),
            source("arxiv_crawl.json", "temporal_recovery_arxiv.json")]


def questions():
    retrieval, answers = load("rag_retrieval.json"), load("rag_answers.json")
    chosen, s = retrieval["chosen"], retrieval["summary"]
    names = {"bm25": "BM25", "hybrid": "BM25 + PageRank, the old default", "embedding": "Embedding",
             "bm25_embedding": "BM25 + embedding, merged", chosen: "Merged, then cocitation from the 5 best hits"}
    rows = [[label, f3(s[k]["ndcg"]), "[{:.3f}, {:.3f}]".format(*s[k]["ndcg_ci95"]), f3(s[k]["precision"]),
             f3(s[k]["map"]), f"{s[k]['ms_p50']:.0f} ms"] for k, label in names.items()]
    p = retrieval["paired"]
    v = retrieval["validation"]
    a, p5 = answers, answers["precision_at_5"]
    answer_rows = [["Answers parsed", f"{a['parsed']} of {a['questions']}"],
                   ["Sentences, quotes, quotes found word for word in the cited paper",
                    f"{a['sentences']}, {a['quotes']}, {a['quotes_found']}"],
                   ["Quotes that cite a number outside the ten papers", f"{a['outside_list']}"],
                   ["Quotes not found that cite a paper without an abstract", f"{a['missing_without_abstract']}"],
                   ["P@5 of the first five retrieved papers, of the model's picks with them, of the model's picks "
                    "without them", f"{f3(p5['retrieval'])}, {f3(p5['rag'])}, {f3(p5['closed'])}"],
                   ["Papers named without retrieval, with the exact title of a paper in the corpus or in Semantic "
                    "Scholar, in the corpus", f"{a['named']}, {a['named_found']}, {a['named_in_corpus']}"],
                   ["Median seconds per answer with and without retrieval",
                    f"{a['seconds_p50']['rag']:.1f}, {a['seconds_p50']['closed']:.1f}"]]
    return ["## Test 4: a question before any paper is saved",
            f"Each of the {retrieval['test']['tasks']} papers of Test 1 gives a question, its title, and the papers to "
            "find are all its references up to 2020. The validation year 2018, with "
            f"{v['tasks']} papers from 2019 and 2020, chose `{chosen}` among 30 settings "
            f"(nDCG@10 {f3(v['ndcg'][chosen])}, against {f3(v['ndcg']['bm25_embedding'])} for the merged search). "
            f"Merged minus BM25: {span(p['merged_minus_bm25'])}. Merged minus BM25 + PageRank: "
            f"{span(p['merged_minus_hybrid'])}. Cocitation step minus merged: {span(p['chosen_minus_merged'])}.",
            table(["Retrieval", "nDCG@10", "95% interval", "P@10", "MAP@10", "Median time"], rows),
            f"Answers of {a['model']} (reasoning effort {a['reasoning_effort']}) to {a['questions']} of these "
            "questions, with the ten retrieved papers and without any. A paper counts as a hit when the paper of the "
            "question cites it in its full OpenAlex reference list. A name in parentheses at the end of a title the "
            "model gives, as in (TransE), is dropped before matching. RAG minus no retrieval, P@5: "
            f"{span(a['paired']['rag_minus_closed'])}. RAG minus the retrieved order: "
            f"{span(a['paired']['rag_minus_retrieval'])}.",
            table(["Measure", "Value"], answer_rows),
            source("rag_retrieval.json", "rag_answers.json", "rag_answers_cache.jsonl")]


def render():
    sha = load("results.json")["corpus_sha256"]
    parts = ["# ResearchLens evaluation results",
             "Every number below is read from a result file in [artifacts/](artifacts/) by `scripts/results_md.py`. "
             "The files hold the per task rows behind each mean. `make evaluate` reruns the experiments, "
             f"`make results` rewrites this page. Corpus snapshot SHA-256: `{sha}`.",
             *main_results(), *paired(), *cut_years(), *learners(), *rankers(), *questions(), *opinion_and_search(), *collection(), *arxiv()]
    return "\n\n".join(parts) + "\n"


def main():
    (ROOT / "RESULTS.md").write_text(render())


if __name__ == "__main__":
    main()
