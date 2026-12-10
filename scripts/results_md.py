"""Write RESULTS.md, the evaluation summary that the report links to, from the saved result files.
Run: uv run python -m scripts.results_md"""
import json
from pathlib import Path

from researchlens.evaluation import METHODS, TEST_FILES, results_table
from researchlens.mining import RRF_K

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
    test1, test2, test3 = (load(name) for name in TEST_FILES)
    load_average = load("latency_recommend.json")["load_average_1min"]
    return [
        "## Main results",
        f"Test 1 keeps the papers up to 2020 and hides a third of the references of {test1['tasks']} later papers "
        f"({test1['hidden_edges']:,} hidden). Test 2 predicts the papers {test2['authors']} authors cite for the first "
        f"time after 2020 ({test2['targets']:,} targets). Test 3 hides {test3['hidden_links']} random citation links "
        f"of {test3['tasks']} papers. Every method ranks through the recommend() function of the app. "
        f"The time is the median per request, warm, in the server process, at a one minute load average of "
        f"{load_average:.1f}.",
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
    periods = load("random_split.json")["by_period"]
    period_rows = [[name, part["tasks"], *(f3(part["ndcg"][m]) for m in ("cocitation", "walk", "ltr")),
                    span(part["walk_minus_cocitation"]), span(part["ltr_minus_cocitation"])]
                   for name, part in (("Paper up to 2020", periods["up_to_2020"]),
                                      ("Paper after 2020", periods["after_2020"]))]
    return [
        "## Paired differences",
        "Differences in nDCG@10 on the same tasks, with 95% paired bootstrap intervals (2,000 samples, seed 42). "
        "Bold intervals exclude zero.",
        table(["Comparison", "Test 1", "Test 2", "Test 3"], rows),
        "Test 3 split by the publication year of the paper whose links are hidden, nDCG@10.",
        table(["Tasks of Test 3", "Tasks", "Cocitation", "Random walk", "Learning to rank",
               "Walk \u2212 cocitation", "Learning to rank \u2212 cocitation"], period_rows),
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


def fresh_test():
    run = load("temporal_recovery_fresh_2026.json")
    rows = [[label, *(f3(run["summary"][m][k]) for k in ("ndcg", "hit", "precision", "map"))]
            for m, label in METHODS.items()]
    gaps = [[label, span(run["paired"][key])] for label, key in (
        ("Random walk \u2212 cocitation", "walk_minus_cocitation"),
        ("Learning to rank \u2212 random walk", "ltr_minus_walk"),
        ("Learning to rank \u2212 rank fusion", "ltr_minus_fusion"))]
    return ["## Test 1 on papers of 2026",
            "The protocol was fixed and published in scripts/collect_fresh.py before any of these papers was fetched, "
            f"and the test ran once. OpenAlex sampled {run['later_papers']['papers']:,} works of 2026 that cite the "
            f"corpus. The {run['tasks']} that cite at least six corpus papers give the tasks, with "
            f"{run['hidden_edges']} hidden references, and the graph is the whole corpus, which ends in 2025.",
            table(["Method", "nDCG@10", "Hit@10", "P@10", "MAP@10"], rows),
            table(["Paired difference in nDCG@10", "Mean [95% interval]"], gaps),
            source("temporal_recovery_fresh_2026.json")]


def citation_sentiment():
    result = load("citation_sentiment.json")
    held, corpus = result["held_out"], result["corpus"]
    names = {"majority": "Most common label", "polar_phrases": "Athar's polar phrases",
             "tfidf_logreg": "TF-IDF + logistic regression"}
    rows = [[label, f3(s["macro_f1"]), "[{:.3f}, {:.3f}]".format(*s["macro_f1_ci95"]), f3(s["accuracy"]),
             f3(s["f1"]["positive"]), f3(s["f1"]["negative"])]
            for k, label in names.items() for s in [held["summary"][k]]]
    counts = ", ".join(f"{n:,} {label}" for label, n in sorted(result["label_counts"].items()))
    labels = ", ".join(f"{n:,} {label}" for label, n in sorted(corpus["sentence_labels"].items()))
    share = corpus["suggestions_with_sentences"] / corpus["suggestions"]
    polar = corpus["suggestions_with_polar_sentences"] / corpus["suggestions"]
    return ["## Sentiment of citation sentences",
            f"Athar's corpus holds {result['sentences']:,} citation sentences of the ACL Anthology labeled by hand "
            f"({counts}). The sentences about {held['cited_papers']['test']} of the "
            f"{sum(held['cited_papers'].values())} cited papers, {held['sentences']['test']:,} sentences, are held out. "
            "Intervals come from a bootstrap over the held out cited papers. Classifier minus polar phrases, macro F1: "
            f"{span(held['tfidf_logreg_minus_polar_phrases'])}.",
            table(["Method", "Macro F1", "95% interval", "Accuracy", "F1 positive", "F1 negative"], rows),
            f"In our corpus, Semantic Scholar gives a citation sentence for {corpus['links_with_sentences']:,} of the "
            f"{corpus['links']:,} citation links and for {corpus['cited_papers_with_sentences']:,} of the "
            f"{corpus['cited_papers']:,} cited papers. The classifier, fit on all of Athar's sentences, labels its "
            f"{corpus['sentences']:,} sentences {labels}. Of the {corpus['suggestions']:,} suggestions of learning to "
            f"rank in the three tests, {100 * share:.1f}% have a citation sentence and {100 * polar:.1f}% a positive "
            "or negative one.",
            source("citation_sentiment.json")]


def learners():
    labels = {"logistic": "Logistic regression (app)", "hgb": "Gradient boosting", "xgb": "XGBoost classifier",
              "xgb_rank": "XGBoost, ranking objective", "logistic_no_ranks": "Logistic regression, without the ranks",
              "logistic_embedding": "Logistic regression, with two embedding signals",
              "logistic_sentiment": "Logistic regression, with two sentiment signals"}
    data = load("ltr_learners.json")
    result, tasks = data["learners"], data["tasks_per_cutoff"]
    rows = [[label, f3(result[k]["validation_ndcg"]), *(f3(result[k]["test"][s]["ndcg"]) for s in SUITES)]
            for k, label in labels.items()]
    rows += [["Walk score alone", f3(data["walk_alone"]["validation_ndcg"]), "", "", ""]]
    rows += [[f"{labels[k]} \u2212 app model", span(result[k]["validation_minus_app"]),
              *(span(result[k]["test"][s]["minus_app"]) for s in SUITES)]
             for k in labels if k != data["app_learner"]]
    rows += [["Walk score alone \u2212 app model", span(data["walk_alone"]["validation_minus_app"]), "", "", ""]]
    first, last = data["validation_training_cutoffs"][0], data["validation_training_cutoffs"][-1]
    return ["## Learners for the learning to rank model",
            f"Same candidates, signals and {sum(tasks.values()):,} training tasks. Validation uses the "
            f"{tasks[str(data['validation_cutoff'])]} tasks of cut year {data['validation_cutoff']}, scored by models "
            f"trained on the cut years {first} to {last}, so that no citing paper is on both sides, and a hidden paper "
            "outside the candidates counts as missed, as in the tests. Gradient boosting and both XGBoost models are "
            "within noise of logistic regression there, so the app takes the simplest, logistic regression. The last "
            "three rows change its inputs; the sentiment signals count the positive and negative citation sentences "
            "about a candidate, an ablation we fixed before the sentences had labels. Every model is then refit on "
            "all cut years for the tests.",
            table(["Learner", "Validation", "Test 1", "Test 2", "Test 3"], rows), source("ltr_learners.json")]


def walks():
    result = load("walk_selection.json")
    names = {"cocitation": "Cocitation", "p3": "P3", "rp3beta": "RP3beta", "salsa": "Personalized SALSA",
             "ease": "EASE", "ials": "iALS", "gfcf": "GF-CF"}
    options = {"beta": "beta", "restart": "restart", "lam": "lambda", "half_life": "half life", "factors": "factors",
               "reg": "lambda", "alpha": "alpha", "vectors": "vectors", "weight": "weight"}

    def label(setting):
        extra = ", ".join(f"{options[k]} {v}" for k, v in setting["options"].items())
        return names[setting["method"]] + (f", {extra}" if extra else "")

    def either(method, option):
        values = sorted({s["options"][option] for s in result["grids"][method]})
        return ", ".join(f"{v:g}" for v in values[:-1]) + f" or {values[-1]:g}"

    rows = [[label(s), f3(s["selection"]), span(s["minus_chosen"]), *(f3(s[t]) for t in SUITES)]
            for s in result["settings"]]
    gains = [["Chosen walk \u2212 cocitation", *(span(result["chosen_minus_cocitation"][t]) for t in SUITES)]]
    grids = [[label(s), f3(s["selection"])] for method in ("ials", "gfcf")
             for s in sorted(result["grids"][method], key=lambda s: -s["selection"])]
    years = result["tasks_by_year"]
    return ["## Choosing the walk",
            "Random walks (P3, RP3beta, personalized SALSA, P3 with a time weight), a linear item model (EASE), matrix "
            "factorization (iALS) and a graph filter (GF-CF) on the citation graph, where a citing paper is a user and "
            "the papers it cites are its items. Each setting ranks every candidate it scores above zero. The choice "
            f"uses only the {result['selection_tasks']:,} tasks of the cut years {min(years)} to {max(years)}, "
            f"{min(years.values())} to {max(years.values())} per year, built like the training tasks of learning to "
            f"rank, from {result['selection_units']:,} citing papers and authors. Selection is the mean nDCG@10 over "
            f"them, and the difference is from the chosen {label(result['chosen'])}, with a paired bootstrap that "
            f"resamples whole citing papers and authors. iALS and GF-CF show the best of their {len(result['grids']['ials'])} and "
            f"{len(result['grids']['gfcf'])} settings by selection. iALS tried every combination of factors "
            f"{either('ials', 'factors')}, lambda {either('ials', 'reg')} and alpha {either('ials', 'alpha')}, and "
            f"GF-CF every combination of vectors {either('gfcf', 'vectors')} and weight {either('gfcf', 'weight')}. "
            "The list below gives the selection score of each.",
            table(["Setting", "Selection", "Difference", "Test 1", "Test 2", "Test 3"], rows),
            table(["Difference in nDCG@10", "Test 1", "Test 2", "Test 3"], gains),
            "<details><summary>Every setting of iALS and GF-CF</summary>",
            table(["Setting", "Selection"], grids), "</details>", source("walk_selection.json")]


def rankers():
    latency = load("latency_recommend.json")["summary"]
    llm, slms = load("llm_ranker_graph_pool100.json"), load("slm_ranker_pool100.json")
    slm = next(m for name, m in slms["models"].items() if "-1.5b-" in name)

    def row(label, per_suite, time):
        return [label, *(f3(per_suite[s]["ndcg"]) for s in SUITES), time]

    def seconds(result):
        return f"{result['seconds_per_request']['p50']:.2f} s"

    rows = [row("Rank fusion order", {s: llm["baselines"][s]["fusion"] for s in SUITES},
                f"{latency['fusion']['p50_ms']:.0f} ms"),
            row("Learning to rank", {s: llm["baselines"][s]["ltr_pool"] for s in SUITES},
                f"{latency['ltr']['p50_ms']:.0f} ms"),
            row("SLM Qwen2.5 1.5B, one paper at a time", slm["suites"], seconds(slm)),
            row("LLM GLM 5.3 Flash, with citation evidence", llm["suites"], seconds(llm))]
    gaps = [["SLM \u2212 learning to rank", *(span(slm["suites"][s]["minus_ltr_pool"]) for s in SUITES)],
            ["LLM \u2212 learning to rank", *(span(llm["suites"][s]["minus_ltr_pool"]) for s in SUITES)]]
    winners = [name for name, m in (("the SLM", slm), ("the LLM", llm)) if m["beats_ltr"]["ltr_pool"]]
    return ["## Language models as rankers",
            "Every ranker reorders the same candidates, the first 100 papers of rank fusion. The rule, fixed before "
            "the runs: a language model wins if its gain over learning to rank has an interval above zero in at least "
            f"two of the three tests. {' and '.join(winners).capitalize() + ' won' if winners else 'None did'}.",
            table(["Ranker", "Test 1", "Test 2", "Test 3", "Median time"], rows),
            table(["Difference in nDCG@10", "Test 1", "Test 2", "Test 3"], gaps),
            source("slm_ranker_pool100.json", "llm_ranker_graph_pool100.json")]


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
    scored = results["opinion"]["aspect_scores"]
    aspect_rows = [[aspect, a["peerread_aspect"].replace("_", " "), a["reviews"], a["with_sentence"],
                    f"{a['low']} / {a['high']}", f3(a["balanced_accuracy"]), f3(a["spearman_with_rating"])]
                   for aspect, a in scored["aspects"].items()]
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
            "## Aspect rules against PeerRead's aspect scores",
            f"PeerRead scores aspects from 1 to 5 in {scored['reviews']} of the reviews, all splits. A score of 1 or 2 is "
            "low and 4 or 5 high. Balanced accuracy of the sign of the aspect sentences, over the low and high reviews "
            "where the rules give a sign; chance is 0.5. The last column is the Spearman correlation between the aspect "
            "score and the reviewer's overall score.",
            table(["Our aspect", "PeerRead aspect", "Reviews with a score", "With a sentence on it",
                   "Low / high with a sign", "Balanced accuracy", "Spearman with overall score"], aspect_rows),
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
            f"{results['retrieval']['queries']} test claims over {results['retrieval']['documents']:,} abstracts. The "
            "embedding is bge-small-en-v1.5 on the title and abstract; the merged search fuses its 100 closest "
            f"documents with the 100 best by BM25 (reciprocal rank fusion, k = {RRF_K}). "
            f"Embedding minus BM25: {span(paired_search['embedding_minus_bm25'])}. Merged minus BM25: "
            f"{span(paired_search['merged_minus_bm25'])}. Merged minus embedding: "
            f"{span(paired_search['merged_minus_embedding'])}. Queries are embedded as they are: on the "
            f"{prefix['claims']} train claims, nDCG@10 is {f3(prefix['none'])} without the prefix of the model card "
            f"and {f3(prefix['model_card'])} with it. The times were measured at a one minute load average of "
            f"{max(results['latency']['load_average_1min']):.1f} or less.",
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
            ["Catalog search, median and 95th percentile ms, one minute load average",
             f"{catalog['latency']['p50_ms']:.1f}, {catalog['latency']['p95_ms']:.1f}, "
             f"{max(catalog['latency']['load_average_1min']):.1f}"],
            ["Catalog URLs checked against robots.txt, disallowed",
             f"{robots['catalog']['urls']}, {len(robots['catalog']['disallowed'])}"],
            ["NeurIPS review URLs checked against robots.txt, disallowed",
             f"{robots['reviews']['urls']:,}, {len(robots['reviews']['disallowed'])}"]]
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


def review_sections():
    result = load("review_sections.json")
    polarity, aspects = result["polarity"], result["aspects"]["aspects"]
    names = {"majority": "Most common label", "polar_phrases": "Athar's polar phrases",
             "review_words": "Our review words", "hu_liu": "Lexicon of Hu and Liu",
             "tfidf_logreg": "TF-IDF + logistic regression"}
    rows = [[label, f3(s["macro_f1"]), "[{:.3f}, {:.3f}]".format(*s["macro_f1_ci95"]),
             *(f3(s["f1"][k]) for k in ("positive", "negative", "objective"))]
            for k, label in names.items() for s in [polarity["summary"][k]]]
    differences = "; ".join(f"{names[k]} {span(d)}" for k, d in polarity["tfidf_logreg_minus"].items())
    aspect_rows = [[aspect, a["section"], f"{a['sentences']:,}", f3(a["precision"]), f3(a["recall"]),
                    f3(a["balanced_accuracy"]), "[{:.3f}, {:.3f}]".format(*a["balanced_accuracy_ci95"])]
                   for aspect, a in aspects.items()]
    return ["## Sentences of NeurIPS 2020 reviews, labeled by their section",
            f"{result['reviews']:,} reviews of {sum(result['papers'].values()):,} papers, crawled from the proceedings. "
            f"The test set holds the sentences of {result['papers']['test']} papers. The section labels a sentence: "
            "Strengths positive, Weaknesses negative, Summary and Contributions objective. Intervals come from a "
            f"bootstrap over test papers. Classifier minus each word list, macro F1: {differences}.",
            table(["Method", "Macro F1", "95% interval", "F1 positive", "F1 negative", "F1 objective"], rows),
            "The aspect rules on the test sentences of three sections, sentence by sentence. Chance gives a balanced "
            "accuracy of 0.5.",
            table(["Aspect", "Section", "Sentences", "Precision", "Recall", "Balanced accuracy", "95% interval"],
                  aspect_rows),
            source("review_sections.json", "neurips_crawl.json")]


def review_label_check():
    """Checks added after the test of review sentences, by scripts/check_review_labels.py."""
    check = load("review_label_check.json")

    def accuracy(s):
        return f"{f3(s['balanced_accuracy'])} [{f3(s['balanced_accuracy_ci95'][0])}, {f3(s['balanced_accuracy_ci95'][1])}]"

    rows = [[aspect, a["peerread_aspect"], f"{a['word_rules']['low']} / {a['word_rules']['high']}",
             accuracy(a["word_rules"]), f"{a['classifier']['low']} / {a['classifier']['high']}",
             accuracy(a["classifier"])] for aspect, a in check["aspect_scores"].items()]
    overall, asks = check["overall_score"], check["questions"]
    rho = {k: f"{f3(overall[k]['spearman'])} [{f3(overall[k]['spearman_ci95'][0])}, "
              f"{f3(overall[k]['spearman_ci95'][1])}]" for k in ("word_rules", "classifier")}
    shares = ", ".join(f"{s} {100 * v:.1f}%" for s, v in asks["share_by_section"].items())
    return ["## Checks added after the test of review sentences",
            "None of these was fixed in advance. On PeerRead reviews scored low (1 or 2) or high (4 or 5) on an "
            "aspect, the sign of the aspect sentences against that score, from the word rules and from the "
            "classifier's labels; chance gives a balanced accuracy of 0.5.",
            table(["Aspect", "PeerRead score", "Word rules, low / high", "Balanced accuracy",
                   "Classifier, low / high", "Balanced accuracy"], rows),
            f"Share of positive minus negative aspect sentences against the reviewer's score, Spearman over "
            f"{overall['reviews']:,} reviews: word rules {rho['word_rules']}, classifier {rho['classifier']}, "
            f"difference {span(overall['classifier_minus_word_rules'])}. Questions among the NeurIPS test sentences: "
            f"{shares}. Without the {asks['questions']:,} questions, the classifier reaches macro F1 "
            f"{f3(asks['macro_f1_without_questions'])} [{f3(asks['macro_f1_without_questions_ci95'][0])}, "
            f"{f3(asks['macro_f1_without_questions_ci95'][1])}].",
            source("review_label_check.json")]


def render():
    sha = load("results.json")["corpus_sha256"]
    parts = ["# ResearchLens evaluation results",
             "Every number below is read from a result file in [artifacts/](artifacts/) by `scripts/results_md.py`. "
             "The files hold the per task rows behind each mean. `make evaluate` reruns the experiments, "
             f"`make results` rewrites this page. Corpus snapshot SHA-256: `{sha}`.",
             *main_results(), *paired(), *walks(), *cut_years(), *fresh_test(), *learners(), *rankers(),
             *citation_sentiment(), *review_sections(), *review_label_check(), *opinion_and_search(),
             *collection(), *arxiv()]
    return "\n\n".join(parts) + "\n"


def main():
    (ROOT / "RESULTS.md").write_text(render())


if __name__ == "__main__":
    main()
