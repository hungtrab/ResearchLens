"""Every number in the final report and the slides must come from a saved result file.

Each table row is rebuilt from artifacts/ and must appear whole, so a wrong cell cannot hide behind the same value
quoted elsewhere. When a script is rerun and a number moves, these tests name the text that needs updating."""
import json
import re
from pathlib import Path

import pytest

from researchlens.evaluation import METHODS, results_table
from scripts.results_md import render

ROOT = Path(__file__).resolve().parents[1]
REPORT = (ROOT / "report/main.tex").read_text()
SLIDES = (ROOT / "slides/main.tex").read_text()
SUITES = ("E2", "E2b", "E3")


def load(name):
    return json.loads((ROOT / "artifacts" / name).read_text())


TEMPORAL, AUTHOR, HOLDOUT = load("temporal_recovery.json"), load("author_next.json"), load("holdout_fusion.json")
CUTS = {2020: TEMPORAL, 2021: load("temporal_recovery_2021.json"), 2022: load("temporal_recovery_2022.json")}
DECISION, TOPIC, ROUND2 = load("decision_model.json"), load("decision_query_model.json"), load("decision_model_round2.json")
LEARNERS = load("decision_learners.json")["learners"]
LATENCY = load("latency_recommend.json")["summary"]
RESULTS, CATALOG, WITNESSES = load("results.json"), load("catalog_results.json"), load("future_witnesses.json")
ROBOTS = load("robots_audit.json")
ARXIV, ARXIV_TEST1 = load("arxiv_crawl.json"), load("temporal_recovery_arxiv.json")
LLM20, GRAPH20, GRAPH100 = load("llm_ranker.json"), load("llm_ranker_graph.json"), load("llm_ranker_graph_pool100.json")
SLM20, SLM100 = load("slm_ranker.json"), load("slm_ranker_pool100.json")
QUESTIONS, ANSWERS = load("rag_retrieval.json"), load("rag_answers.json")
QUESTION_ROWS = (("bm25", "BM25"), ("hybrid", "BM25 + PageRank, the former default"), ("embedding", "Embedding"),
                 ("bm25_embedding", "BM25 + embedding, merged"), (QUESTIONS["chosen"], "Merged, then cocitation from 5 results"))
TABLE = {row["method"]: row for row in results_table(ROOT / "artifacts")}


def f3(x):
    return f"{x:.3f}"


def bound(x):
    return f3(x) if x >= 0 else "$-$" + f3(-x)


def signed(x):
    return "+" + f3(x) if x >= 0 else "$-$" + f3(-x)


def span(d):
    """A mean difference with its interval, as the report prints it: +0.064 [0.042, 0.087]."""
    return f"{signed(d['mean'])} [{bound(d['ci95'][0])}, {bound(d['ci95'][1])}]"


def three(values):
    return f"{f3(values[0])}, {f3(values[1])} and {f3(values[2])}"


def has_row(text, cells):
    """True when the cells appear in this order as one complete table row."""
    return re.search(re.escape(" & ".join(cells)) + r"\s*\\\\", text) is not None


def slm(result, size):
    return next(m for name, m in result["models"].items() if f"-{size}-" in name)


@pytest.mark.parametrize("method", METHODS)
def test_main_table_row(method):
    row = TABLE[method]
    cells = [f3(v) for pair in zip(row["ndcg"], row["hit"]) for v in pair]
    ms = f"{LATENCY[method]['p50_ms']:.1f}" if method in LATENCY else "n/a"
    assert has_row(REPORT, [row["label"], *cells, ms])


PAIRED = {
    label: tuple(test["paired"][key] for test in (TEMPORAL, AUTHOR, HOLDOUT))
    for label, key in (("Rank fusion $-$ hybrid", "fusion_minus_hybrid"),
                       ("Rank fusion $-$ cocitation", "fusion_minus_cocitation"),
                       ("Decision model $-$ rank fusion", "decision_minus_fusion"),
                       ("Decision model + topic $-$ rank fusion", "decision_topic_minus_fusion"))
}


@pytest.mark.parametrize("label", PAIRED)
def test_paired_table_row(label):
    assert has_row(REPORT, [label, *map(span, PAIRED[label])])


@pytest.mark.parametrize("label", PAIRED)
def test_slide_paired_table_marks_intervals_that_exclude_zero(label):
    values, intervals = [], []
    for d in PAIRED[label]:
        low, high = d["ci95"]
        values.append(rf"\textbf{{{signed(d['mean'])}}}" if low > 0 or high < 0 else signed(d["mean"]))
        intervals.append(rf"\ci{{{bound(low)}, {bound(high)}}}")
    assert has_row(SLIDES, [label, *values])
    assert " & ".join(intervals) in SLIDES


@pytest.mark.parametrize("suite, test", list(zip(SUITES, (TEMPORAL, AUTHOR, HOLDOUT))), ids=SUITES)
def test_decision_model_scores_match_the_app_path(suite, test):
    """The trained models' own test runs and the app path through recommend() give the same scores."""
    for method, trained in (("decision", DECISION), ("decision_topic", TOPIC)):
        assert test["summary"][method]["ndcg"] == trained["test"][suite]["ndcg"]
        assert test["summary"][method]["hit"] == trained["test"][suite]["hit"]
        assert test["paired"][f"{method}_minus_fusion"] == trained["test"][suite]["minus_fusion"]


def cut_rows():
    yield ["Tasks", *(str(c["tasks"]) for c in CUTS.values())]
    yield ["Hidden references", *(str(c["hidden_edges"]) for c in CUTS.values())]
    yield ["Papers, edges in the cut graph",
           *(f"{c['historical_papers']:,}, {c['historical_edges']:,}" for c in CUTS.values())]
    for method in ("cocitation", "hybrid", "fusion", "decision", "decision_topic"):
        yield [METHODS[method], *(f3(c["summary"][method]["ndcg"]) for c in CUTS.values())]
    for label, key in (("Rank fusion $-$ hybrid", "fusion_minus_hybrid"),
                       ("Rank fusion $-$ cocitation", "fusion_minus_cocitation"),
                       ("Decision model $-$ rank fusion", "decision_minus_fusion"),
                       ("Decision model + topic $-$ rank fusion", "decision_topic_minus_fusion")):
        yield [label, *(span(c["paired"][key]) for c in CUTS.values())]


@pytest.mark.parametrize("cells", list(cut_rows()), ids=lambda cells: cells[0])
def test_cut_year_table_row(cells):
    assert has_row(REPORT, cells)


LEARNER_LABELS = {"logistic": "Logistic regression", "hgb_no_ranks": "Gradient boosting, raw signals",
                  "hgb": "Gradient boosting, raw signals and ranks (app)", "xgb": "XGBoost classifier",
                  "xgb_rank": "XGBoost, ranking objective"}


@pytest.mark.parametrize("key", LEARNER_LABELS)
def test_learner_table_row(key):
    learner = LEARNERS[key]
    cells = [f3(learner["validation_ndcg"]), *(f3(learner["test"][s]["ndcg"]) for s in SUITES)]
    assert has_row(REPORT, [LEARNER_LABELS[key], *cells])


def test_app_learner_is_the_shipped_model():
    hgb = LEARNERS["hgb"]
    assert hgb["validation_ndcg"] == DECISION["validation_ndcg"]
    assert all(hgb["test"][s]["ndcg"] == DECISION["test"][s]["ndcg"] for s in SUITES)


def test_xgboost_differences_are_quoted():
    spans = [span(LEARNERS["xgb"]["test"][s]["minus_hgb"]) for s in SUITES]
    assert all(s.lstrip("+") in REPORT for s in spans)
    assert f"gains {spans[0]} on Test 1 only" in SLIDES


def ranker_rows():
    fusion_ms, decision_ms = f"{LATENCY['fusion']['p50_ms']:.0f} ms", f"{LATENCY['decision']['p50_ms']:.0f} ms"

    def row(label, per_suite, time):
        return [label, *(f3(per_suite[s]["ndcg"]) for s in SUITES), time]

    def seconds(result):
        return f"{result['seconds_per_request']['p50']:.2f} s"

    yield row("Rank fusion order", {s: LLM20["baselines"][s]["fusion"] for s in SUITES}, fusion_ms)
    yield row("Decision model", {s: LLM20["baselines"][s]["decision_pool"] for s in SUITES}, decision_ms)
    for size, label in (("0.5b", "SLM 0.5B"), ("1.5b", "SLM 1.5B")):
        yield row(label, slm(SLM20, size)["suites"], seconds(slm(SLM20, size)))
    yield row("LLM, text only", LLM20["suites"], seconds(LLM20))
    yield row("LLM + graph RAG", GRAPH20["suites"], seconds(GRAPH20))
    yield row("Decision model", {s: GRAPH100["baselines"][s]["decision_pool"] for s in SUITES}, decision_ms)
    for size, label in (("0.5b", "SLM 0.5B"), ("1.5b", "SLM 1.5B")):
        yield row(label, slm(SLM100, size)["suites"], seconds(slm(SLM100, size)))
    yield row("LLM + graph RAG", GRAPH100["suites"], seconds(GRAPH100))


@pytest.mark.parametrize("cells", list(ranker_rows()), ids=lambda cells: " ".join(cells[:2]))
def test_ranker_table_row(cells):
    assert has_row(REPORT, cells)


def test_rankers_saw_the_same_candidates_and_none_won():
    def baselines(result):
        return {s: {k: v for k, v in result["baselines"][s].items() if k != "tasks"} for s in SUITES}

    assert baselines(LLM20) == baselines(GRAPH20) == baselines(SLM20)
    assert baselines(GRAPH100) == baselines(SLM100)
    verdicts = [r["beats_decision"] for r in (LLM20, GRAPH20, GRAPH100)]
    verdicts += [m["beats_decision"] for r in (SLM20, SLM100) for m in r["models"].values()]
    assert not any(v for verdict in verdicts for v in verdict.values())
    assert LLM20["seeds_shown"] == 30 and "titles of up to 30 saved papers" in REPORT


def opinion_claims():
    opinion = RESULTS["opinion"]
    by = {s["method"]: s for s in opinion["summary"]}
    lr, lexicon, majority = by["tfidf_logreg"], by["aspect_lexicon"], by["majority"]
    low, high = lr["macro_f1_ci95"]
    yield f"macro F1 of {f3(lr['macro_f1'])} [{f3(low)}, {f3(high)}] and accuracy {f3(lr['accuracy'])}"
    yield f"aspect lexicon reaches {f3(lexicon['macro_f1'])}"
    yield f"most common label {f3(majority['macro_f1'])}"
    yield f"development reviews was {f3(opinion['dev_macro_f1'])}"
    labels, matrix = opinion["labels"], lr["confusion_matrix"]
    critical, mixed, positive = (labels.index(x) for x in ("critical", "mixed", "positive"))
    opposite = matrix[critical][positive] + matrix[positive][critical]
    ends = sum(matrix[critical]) + sum(matrix[positive])
    yield f"{opposite} of the {ends} critical or positive reviews"
    yield f"{matrix[mixed][positive]} of the {sum(matrix[mixed])} mixed reviews were predicted positive"
    rating = opinion["rating"]
    ridge, mean = ({s["method"]: s for s in rating["summary"]}[k] for k in ("tfidf_ridge", "train_mean"))
    low, high = ridge["rmse_ci95"]
    yield f"RMSE {f3(ridge['rmse'])} [{f3(low)}, {f3(high)}] and mean absolute error {f3(ridge['mae'])}"
    yield f"against {f3(mean['rmse'])} and {f3(mean['mae'])} for always predicting the mean training score"
    yield f"The difference in RMSE is {span(rating['ridge_minus_mean_rmse'])}"
    yield f"penalty of {rating['alpha']:g} reached {f3(rating['dev_rmse'][str(rating['alpha'])])}"
    yield f"RMSE {f3(ridge['rmse'])}, against {f3(mean['rmse'])} for always predicting the mean score"
    sizes, papers = opinion["split_sizes"], opinion["paper_counts"]
    yield f"leaves {sum(sizes.values()):,} reviews"
    yield (f"{sizes['train']:,} training, {sizes['dev']} development and {sizes['test']} test reviews, "
           f"from {papers['train']}, {papers['dev']} and {papers['test']} papers")


def search_and_diversity_claims():
    by = {s["method"]: s for s in RESULTS["retrieval"]["summary"]}
    bm25, tfidf = by["bm25"], by["tfidf"]
    yield (f"BM25 reaches nDCG@10 of {f3(bm25['ndcg_at_10'])} [{f3(bm25['ndcg_at_10_ci95'][0])}, "
           f"{f3(bm25['ndcg_at_10_ci95'][1])}] and MAP {f3(bm25['map'])}")
    yield (f"against {f3(tfidf['ndcg_at_10'])} [{f3(tfidf['ndcg_at_10_ci95'][0])}, {f3(tfidf['ndcg_at_10_ci95'][1])}] "
           f"and {f3(tfidf['map'])} for TF-IDF")
    rec = {s["method"]: s for s in RESULTS["recommendation"]["summary"]}
    plain, mmr = rec["hybrid"], rec["hybrid_mmr"]
    yield f"from {f3(plain['diversity'])} to {f3(mmr['diversity'])}"
    yield f"from {100 * plain['catalog_coverage']:.2f}\\% to {100 * mmr['catalog_coverage']:.2f}\\%"
    yield f"from {f3(plain['ndcg_at_10'])} to {f3(mmr['ndcg_at_10'])}"
    assert f3(plain["ndcg_at_10"]) == f3(TABLE["hybrid"]["ndcg"][2])
    lat = {m: (LATENCY[m]["p50_ms"], LATENCY[m]["p95_ms"]) for m in LATENCY}
    yield "{:.1f} and {:.1f} ms for cocitation".format(*lat["cocitation"])
    yield "{:.1f} and {:.1f} ms for rank fusion".format(*lat["fusion"])
    yield "{:.1f} and {:.1f} ms for the decision model".format(*lat["decision"])
    yield "{:.1f} and {:.1f} ms with a topic".format(*lat["decision_topic"])
    yield (f"takes {CATALOG['latency']['p50_ms']:.1f} ms at the median and {CATALOG['latency']['p95_ms']:.1f} ms "
           f"at the 95th percentile over {CATALOG['latency']['queries']} queries")


def data_and_graph_claims():
    g = RESULTS["graph"]
    yield f"The corpus has {g['papers']:,} papers, {g['abstracts']:,} of them with an abstract"
    yield f"gives {g['edges']:,} directed edges"
    yield f"{g['isolates']} papers have no edge inside the corpus"
    yield f"component holds {g['largest_component']:,} papers"
    yield f"finds {g['communities']} communities with modularity {f3(g['modularity'])}"
    assert g["isolated_sources"]["PeerRead"] == g["sources"]["PeerRead"]
    yield f"among them all {g['isolated_sources']['PeerRead']} PeerRead papers"
    yield f"(Spearman correlation {f3(g['pagerank_indegree_spearman'])})"
    yield f"({f3(g['pagerank_external_citations_spearman'])})"
    yield f"The result is {CATALOG['papers']:,} papers, {CATALOG['abstracts']:,} of them with an abstract"
    yield f"A check of the {ROBOTS['urls']} URLs of the final crawl against the robots.txt of their hosts finds none"
    yield f"a catalog of {CATALOG['papers']:,} papers from eight AI conferences"
    yield f"{CATALOG['papers']:,} in the catalog; an app"
    yield f"Official paper lists of ICLR, NeurIPS, ICML, CVPR, ACL, EMNLP and NAACL; OpenAlex for AAAI and missing fields & {CATALOG['papers']:,} papers"
    yield f"A search in the conference catalog of {CATALOG['papers']:,} papers"
    yield f"The graph keeps only the {TEMPORAL['historical_papers']:,} papers published up to 2020, with " \
          f"{TEMPORAL['historical_edges']:,} edges"
    yield f"Each of the {TEMPORAL['tasks']} papers"
    yield f"{TEMPORAL['hidden_edges']} in total"
    yield f"For {AUTHOR['authors']} authors"
    yield f"median size of {AUTHOR['median_library']:.0f}"
    yield f"{AUTHOR['targets']:,} in total"
    rec = RESULTS["recommendation"]
    yield f"{rec['tasks']} papers lose {rec['masked_edges']} random citation links"
    per_cut = DECISION["tasks_per_cutoff"]
    yield f"This gives {sum(per_cut.values()):,} tasks"
    yield f"the {per_cut[str(DECISION['validation_cutoff'])]} tasks of cut year {DECISION['validation_cutoff']}"


def result_claims():
    yield f"nDCG@10 of {three(TABLE['cocitation']['ndcg'])}"
    yield f"reaches {three(TABLE['decision']['ndcg'])}"
    yield f"reaches {three(TABLE['decision_topic']['ndcg'])}"
    yield f"by {span(TEMPORAL['paired']['cocitation_minus_graph']).lstrip('+')}"
    yield f"by {span(AUTHOR['paired']['cocitation_minus_content']).lstrip('+')}"
    percent = [f"{round(100 * h)}\\%" for h in TABLE["decision_topic"]["hit"]]
    fusion = [f"{round(100 * h)}\\%" for h in TABLE["fusion"]["hit"]]
    yield f"{percent[0]}, {percent[1]} and {percent[2]} of the tasks, against {fusion[0]}, {fusion[1]} and {fusion[2]}"
    text_only = LLM20["suites"]["E3"]["minus_decision_pool"]
    yield f"by {f3(-text_only['mean'])} [{bound(text_only['ci95'][0])}, {bound(text_only['ci95'][1])}] on Test 3"
    yield ", ".join(span(GRAPH100["suites"][s]["minus_decision_pool"]).lstrip("+") for s in SUITES[:2])
    yield f"reaches {three([GRAPH100['suites'][s]['ndcg'] for s in SUITES])}"
    yield (f"needs {GRAPH100['seconds_per_request']['p50']:.0f} seconds per request where the model needs "
           f"{LATENCY['decision']['p50_ms']:.0f} milliseconds")
    yield f"For {WITNESSES['only_newer_witnesses']} of the {WITNESSES['hidden_with_witness']} hidden papers"
    yield f"moves cocitation from {f3(TABLE['cocitation']['ndcg'][2])} to {f3(WITNESSES['cocitation_ndcg_past_witnesses'])}"
    chosen = ROUND2["validation_ndcg"][ROUND2["chosen"]]
    yield (f"It reached {f3(chosen)} on the validation cut but only {f3(ROUND2['test']['E3']['ndcg'])} on Test 3, "
           f"against {f3(DECISION['test']['E3']['ndcg'])} for the first model")


def arxiv_claims():
    check, missing = ARXIV["check_set"], ARXIV["without_abstract"]
    assert check["correct"] == check["matched"] and missing["abstracts_filled"] == ARXIV_TEST1["abstracts_filled"]
    yield f"abstracts from the arXiv API for {missing['abstracts_filled']} papers that had none"
    yield f"Atom XML & {ARXIV['matched']} papers"
    yield (f"On a check set of {check['papers']} papers whose arXiv identifier OpenAlex gives, the crawler matched "
           f"{check['matched']}, all to the right identifier, so precision is {f3(check['precision'])} and recall "
           f"{f3(check['recall'])}")
    yield f"Among these {missing['papers']} papers, it found {missing['matched']} on arXiv and filled their abstracts"
    yield (f"For {missing['no_result']} the API returned no result, for {missing['other_titles']} only results with "
           f"other titles, and for {missing['same_title_other_authors']} a result with the same title by other authors")
    yield f"The arXiv crawler finds {missing['abstracts_filled']} of these abstracts"
    deltas = ARXIV_TEST1["arxiv_minus_snapshot"]
    assert max(abs(d["mean"]) for d in deltas.values()) <= 0.004
    assert [m for m, d in deltas.items() if d["ci95"][0] > 0] == ["fusion"]
    yield f"When we fill in the {ARXIV_TEST1['abstracts_filled']} abstracts and rerun Test 1"
    yield f"at {span(deltas['fusion'])}"


def embedding_search_claims():
    by = {s["method"]: s for s in RESULTS["retrieval"]["summary"]}
    paired, prefix = RESULTS["retrieval"]["paired_ndcg_at_10"], RESULTS["retrieval"]["query_prefix_train_ndcg_at_10"]
    assert prefix["none"] >= prefix["model_card"], "the app embeds queries without the prefix"
    for method in ("embedding", "bm25_embedding"):
        low, high = by[method]["ndcg_at_10_ci95"]
        yield f"{f3(by[method]['ndcg_at_10'])} [{f3(low)}, {f3(high)}]"
    yield f"{span(paired['embedding_minus_bm25'])} over BM25"
    yield f"close to the best on both, {span(paired['merged_minus_embedding'])} against the embedding on SciFact"
    yield (f"on the {prefix['claims']} training claims it scored {f3(prefix['model_card'])} against "
           f"{f3(prefix['none'])} without it")
    lat = {x["method"]: x for x in RESULTS["latency"]["summary"]}
    yield (f"takes {lat['bm25']['p50_ms']:.1f} ms at the median with BM25 and {lat['bm25_embedding']['p50_ms']:.1f} ms "
           "with the merged search")


def question_claims():
    s, p, v, c, chosen = (QUESTIONS[k] for k in ("summary", "paired", "validation", "cocitation_step", "chosen"))
    yield f"It reuses the {QUESTIONS['test']['tasks']} papers of Test 1"
    yield f"published up to 2020, {c['papers_to_find_per_task']:.1f} on average"
    yield f"The cut year 2018, with {v['tasks']} questions from papers of 2019 and 2020"
    yield f"It reached {f3(v['ndcg'][chosen])} there, against {f3(v['ndcg']['bm25_embedding'])} for the merged search"
    yield f"The merged search beats BM25 by {span(p['merged_minus_bm25'])}"
    yield f"falls below BM25 on these titles, by {span(p['embedding_minus_bm25'])}"
    yield f"the former default of the search box, at {span(p['merged_minus_hybrid'])}"
    yield f"The citation step adds {span(p['chosen_minus_merged'])} to the merged search"
    yield f"adds {f3(p['chosen_minus_merged']['mean'])} nDCG@10 to the search alone"
    yield f"network closeness from the same five results came close, at {f3(v['ndcg']['bm25_embedding+graph@5'])}"
    yield f"which reaches {f3(s[chosen]['ndcg'])} on the test year where the earlier choice reached 0.200"
    yield (f"It helps on {c['tasks_better']} questions, hurts on {c['tasks_worse']} and changes nothing on "
           f"{c['tasks_equal']}")
    yield (f"it brings {c['new_in_top10']:.1f} new papers into the first ten, {c['new_to_find']:.2f} of them papers to "
           f"find, and pushes out {c['dropped_to_find']:.2f} papers to find")


def answer_claims():
    a, p5, paired = ANSWERS, ANSWERS["precision_at_5"], ANSWERS["paired"]
    missing = a["quotes"] - a["quotes_found"]
    yield f"For {a['questions']} questions drawn at random"
    yield f"{a['parsed']} of the {a['questions']} answers were valid JSON"
    yield f"Of the {a['quotes']} quoted phrases, {a['quotes_found']} appear word for word"
    yield f"Of the other {missing}, {a['missing_without_abstract']} cite a paper with no abstract in the corpus"
    yield f"and the remaining {missing - a['missing_without_abstract']} change a word"
    yield (f"at P@5 of {f3(p5['rag'])}, against {f3(p5['retrieval'])} for the first five retrieved papers, "
           f"{span(paired['rag_minus_retrieval'])}")
    yield (f"Without the papers it reaches {f3(p5['closed'])}, and the answers with papers are "
           f"{span(paired['rag_minus_closed'])} better")
    yield f"Of the {a['named']} papers it named, {a['named_found']} carry the exact title"
    yield f"The other {a['named'] - a['named_found']} are invented or renamed"
    yield f"An answer with papers took {a['seconds_p50']['rag']:.1f} seconds at the median"
    yield (f"chooses papers to read first with P@5 of {f3(p5['rag'])}, against {f3(p5['closed'])} when it names "
           f"papers from memory, and {a['quotes_found']} of the {a['quotes']} phrases it quotes")
    yield f"{f3(p5['rag'])} against {f3(p5['closed'])} P@5"


def test_answer_counts_add_up():
    rows, a = ANSWERS["observations"], ANSWERS
    assert len(rows) == a["questions"] == 50 and a["named"] == sum(r["named"] for r in rows)
    assert a["quotes"] - a["quotes_found"] >= a["missing_without_abstract"]
    assert all(r["read_first"] <= a["read"] and r["named"] <= a["read"] for r in rows)


@pytest.mark.parametrize("method,label", QUESTION_ROWS)
def test_question_table_row(method, label):
    m = QUESTIONS["summary"][method]
    cells = [label, f3(m["ndcg"]), f"[{f3(m['ndcg_ci95'][0])}, {f3(m['ndcg_ci95'][1])}]", f3(m["precision"]), f3(m["map"])]
    assert has_row(REPORT, cells)


def test_the_app_retrieves_with_the_setting_chosen_on_validation():
    import inspect
    from researchlens.rag import retrieve
    defaults = inspect.signature(retrieve).parameters
    search, step = QUESTIONS["chosen"].split("+")
    expander, seeds = step.split("@")
    assert (defaults["method"].default, defaults["seeds"].default, defaults["expander"].default) == \
        (search, int(seeds), expander)


@pytest.mark.parametrize("claim", [*result_claims(), *opinion_claims(), *search_and_diversity_claims(),
                                   *data_and_graph_claims(), *arxiv_claims(), *embedding_search_claims(),
                                   *question_claims(), *answer_claims()])
def test_report_quotes_artifact(claim):
    assert claim in REPORT, f"report/main.tex should say {claim!r}; rerun the script or update the text"


WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}


@pytest.mark.parametrize("method", METHODS)
def test_precision_map_table_row(method):
    row = TABLE[method]
    cells = [f3(v) for t in range(3) for v in (row["precision"][t], row["map"][t])]
    assert has_row(REPORT, [row["label"], *cells])


def test_precision_and_map_claims():
    def order(metric, t):
        return sorted(METHODS, key=lambda m: -TABLE[m][metric][t])

    assert all(order("map", t) == order("ndcg", t) for t in range(3))
    assert "MAP@10 orders the eight methods exactly as nDCG@10 does in all three tests" in REPORT
    p = {m: TABLE[m]["precision"] for m in METHODS}
    assert p["decision_topic"][2] > p["decision"][2] > p["cocitation"][2] and p["popular"][1] > p["graph"][1]
    assert f"{f3(p['decision_topic'][2])} and {f3(p['decision'][2])} against {f3(p['cocitation'][2])}" in REPORT
    assert f"{f3(p['popular'][1])} against {f3(p['graph'][1])}" in REPORT
    tests = (TEMPORAL, AUTHOR, HOLDOUT)
    hidden = [len(t["targets"]) for t in TEMPORAL["observations"]]
    assert f"{sum(hidden) / len(hidden):.1f} on average in Test 1" in REPORT
    best = [sum(min(len(t["targets"]), 10) / 10 for t in x["observations"]) / len(x["observations"]) for x in tests]
    assert f"A perfect list would reach {f3(best[0])} on Test 1, {f3(best[1])} on Test 2 and {f3(best[2])} on Test 3" in REPORT


@pytest.mark.parametrize("community", RESULTS["graph"]["community_summaries"], ids=lambda c: str(c["size"]))
def test_community_table_row(community):
    title = community["central"]["title"].replace(" - ", ": ")
    assert has_row(REPORT, [str(community["size"]), ", ".join(community["terms"]), title])


def test_hits_leaders_sit_in_one_community():
    g = RESULTS["graph"]
    community = g["hubs"][0]["community"]
    assert all(h["community"] == community for h in g["hubs"])
    terms = next(c["terms"] for c in g["community_summaries"] if c["community"] == community)
    assert "knowledge" in terms
    same = [a for a in g["authorities"] if a["community"] == community]
    assert all("embedding" in a["title"].lower() for a in same)
    hub_years, years = sorted(h["year"] for h in g["hubs"]), sorted(a["year"] for a in same)
    assert (f"The five best hubs are surveys of knowledge graph research from {hub_years[0]} to {hub_years[-1]}, and "
            f"{WORDS[len(same)]} of the five best authorities are knowledge graph embedding papers from {years[0]} "
            f"and {years[-1]} in the same community") in REPORT
    spread = len({p["community"] for p in g["top_papers"]})
    assert f"its ten best papers come from {WORDS[spread]} communities" in REPORT


def slide_claims():
    yield f"Cocitation scores {three(TABLE['cocitation']['ndcg'])}"
    yield f"reaches {three(TABLE['decision_topic']['ndcg'])}"
    yield f"is {three(TABLE['decision_topic']['hit'])}, against {three(TABLE['fusion']['hit'])} for rank fusion"
    yield f"reaches {three([GRAPH100['suites'][s]['ndcg'] for s in SUITES])}"
    yield f"{GRAPH100['seconds_per_request']['p50']:.0f} s per request against {LATENCY['decision']['p50_ms']:.0f} ms"
    by = {s["method"]: s for s in RESULTS["opinion"]["summary"]}
    yield f"\\bigmetric{{{f3(by['tfidf_logreg']['macro_f1'])}}}"
    yield f"Aspect lexicon {f3(by['aspect_lexicon']['macro_f1'])}, majority label {f3(by['majority']['macro_f1'])}"
    g = RESULTS["graph"]
    yield f"{g['communities']} communities, modularity {f3(g['modularity'])}"
    yield f"(Spearman {f3(g['pagerank_indegree_spearman'])})"
    yield f"\\bigmetric{{{g['papers']:,}}}"
    yield f"\\bigmetric{{{g['edges']:,}}}"
    yield f"\\bigmetric{{{CATALOG['papers']:,}}}"
    yield f"None of the {ROBOTS['urls']} catalog URLs is disallowed by robots.txt"
    yield (f"Found {ARXIV['without_abstract']['abstracts_filled']}. Precision {f3(ARXIV['check_set']['precision'])} "
           f"on {ARXIV['check_set']['papers']} papers with a known arXiv ID")
    yield f"\\bigmetric{{{TEMPORAL['tasks']}}}"
    yield f"\\bigmetric{{{AUTHOR['authors']}}}"
    yield f"\\bigmetric{{{RESULTS['recommendation']['masked_edges']}}}"
    yield f"{CUTS[2021]['tasks']} and {CUTS[2022]['tasks']} test papers"
    yield f"{sum(DECISION['tasks_per_cutoff'].values()):,} tasks"
    yield f"in {LATENCY['decision_topic']['p50_ms']:.0f} ms"
    rating = {r["method"]: r for r in RESULTS["opinion"]["rating"]["summary"]}
    yield f"\\bigmetric{{{f3(rating['tfidf_ridge']['rmse'])}}}"
    yield f"Predicting the mean score gives RMSE {f3(rating['train_mean']['rmse'])}"
    best = [sum(min(len(t["targets"]), 10) / 10 for t in x["observations"]) / len(x["observations"])
            for x in (TEMPORAL, AUTHOR, HOLDOUT)]
    yield f"P@10 of only {three(best)}"
    q = QUESTIONS["summary"]
    for method, label in (("bm25", "BM25"), ("hybrid", "BM25 + PageRank, former default"),
                          ("embedding", "Embedding, bge-small on a CPU"), ("bm25_embedding", "BM25 + embedding, merged")):
        yield f"{label} & {f3(q[method]['ndcg'])}\\"
    yield f"\\textbf{{Merged + cocitation from 5 hits}} & \\textbf{{{f3(q[QUESTIONS['chosen']]['ndcg'])}}}"
    yield f"adds {span(QUESTIONS['paired']['chosen_minus_merged'])} to the merged search"
    yield f"of a question adds {f3(QUESTIONS['paired']['chosen_minus_merged']['mean'])} nDCG@10"
    a = ANSWERS
    yield (f"chooses papers to read first at P@5 {f3(a['precision_at_5']['rag'])}, from memory "
           f"{f3(a['precision_at_5']['closed'])}. {a['quotes_found']} of {a['quotes']} quoted phrases")
    by = {s["method"]: s for s in RESULTS["retrieval"]["summary"]}
    yield (f"{f3(by['embedding']['ndcg_at_10'])} against {f3(by['bm25_embedding']['ndcg_at_10'])} merged and "
           f"{f3(by['bm25']['ndcg_at_10'])} for BM25")


def test_robots_audit_covers_the_current_crawl():
    manifest = json.loads((ROOT / "data/conferences/manifest.json").read_text())
    urls = {u for source in manifest["sources"] for u in source.get("urls", [])}
    assert ROBOTS["urls"] == len(urls) and ROBOTS["disallowed"] == []
    assert CATALOG["papers"] == manifest["papers"] and CATALOG["source_sha256"] == manifest["sha256"]
    assert not any("/static/" in u for u in urls)
    assert ROBOTS["api_endpoints"]["https://export.arxiv.org/api/query"] is False  # the report explains this case


@pytest.mark.parametrize("claim", list(slide_claims()))
def test_slides_quote_artifact(claim):
    assert claim in SLIDES, f"slides/main.tex should say {claim!r}"


def test_documents_link_the_code_and_the_results():
    metadata = (ROOT / "report/metadata.tex").read_text()
    assert r"\newcommand{\RepoURL}{https://github.com/hungtrab/ResearchLens}" in metadata
    assert re.search(r"\\newcommand\{\\ResultsURL\}\{https://github\.com/hungtrab/ResearchLens/blob/main/RESULTS\.md\}",
                     metadata)
    assert (ROOT / "RESULTS.md").exists()
    for text in (REPORT, SLIDES):
        assert r"\url{\RepoURL}" in text and r"\url{\ResultsURL}" in text


def test_results_page_is_up_to_date():
    assert (ROOT / "RESULTS.md").read_text() == render(), "run: uv run python -m scripts.results_md"


@pytest.mark.parametrize("path", ["report/main.tex", "slides/main.tex", "README.md", "RESULTS.md"])
def test_documents_use_no_long_dashes(path):
    text = (ROOT / path).read_text()
    assert "\u2014" not in text and "\u2013" not in text
    prose = [line for line in text.splitlines() if r"\draw" not in line and not line.lstrip().startswith("|")]
    assert not any(" -- " in line or "---" in line for line in prose)
