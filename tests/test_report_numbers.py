"""Every number in the final report and the slides must come from a saved result file.

Each table row is rebuilt from artifacts/ and must appear whole, so a wrong cell cannot hide behind the same value
quoted elsewhere. When a script is rerun and a number moves, these tests name the text that needs updating. The last
tests check the writing rules of the documents."""
import json
import re
from pathlib import Path

import pytest

from researchlens.evaluation import METHODS, results_table
from researchlens.ltr import POOL, SIGNALS
from researchlens.mining import HALF_LIFE
from scripts.results_md import render

ROOT = Path(__file__).resolve().parents[1]
REPORT = (ROOT / "report/main.tex").read_text()
SLIDES = (ROOT / "slides/main.tex").read_text()
SUITES = ("test1", "test2", "test3")


def load(name):
    return json.loads((ROOT / "artifacts" / name).read_text())


TEMPORAL, AUTHOR, RANDOM = load("temporal_recovery.json"), load("author_next.json"), load("random_split.json")
TESTS = (TEMPORAL, AUTHOR, RANDOM)
CUTS = {2020: TEMPORAL, 2021: load("temporal_recovery_2021.json"), 2022: load("temporal_recovery_2022.json")}
LTR, LEARNERS, WALKS = load("ltr_model.json"), load("ltr_learners.json")["learners"], load("walk_selection.json")
LATENCY = load("latency_recommend.json")["summary"]
RESULTS, CATALOG, FUTURE = load("results.json"), load("catalog_results.json"), load("future_cociting.json")
ROBOTS = load("robots_audit.json")
ARXIV, ARXIV_TEST1 = load("arxiv_crawl.json"), load("temporal_recovery_arxiv.json")
LLM20, GRAPH20, GRAPH100 = load("llm_ranker.json"), load("llm_ranker_graph.json"), load("llm_ranker_graph_pool100.json")
SLM20, SLM100 = load("slm_ranker.json"), load("slm_ranker_pool100.json")
TABLE = {row["method"]: row for row in results_table(ROOT / "artifacts")}
MANIFEST = json.loads((ROOT / "data/conferences/manifest.json").read_text())
REVIEWED = {json.loads(line)["paper_id"] for line in (ROOT / "data/reviews.jsonl").open() if line.strip()}


def f3(x):
    return f"{x:.3f}"


def bound(x):
    """A value that rounds to zero prints as 0.000, without a sign."""
    return f3(abs(x)) if f3(abs(x)) == "0.000" or x >= 0 else "$-$" + f3(-x)


def signed(x):
    if f3(abs(x)) == "0.000":
        return "0.000"
    return "+" + f3(x) if x >= 0 else "$-$" + f3(-x)


def span(d):
    """A mean difference with its interval, as the report prints it: +0.064 [0.042, 0.087]."""
    return f"{signed(d['mean'])} [{bound(d['ci95'][0])}, {bound(d['ci95'][1])}]"


def three(values):
    return f"{f3(values[0])}, {f3(values[1])} and {f3(values[2])}"


def percent(x):
    return f"{100 * x:.0f}\\%"


def has_row(text, cells):
    """True when the cells appear in this order as one complete table row."""
    return re.search(re.escape(" & ".join(cells)) + r"\s*\\\\", text) is not None


def slm(result, size):
    return next(m for name, m in result["models"].items() if f"-{size}-" in name)


def walk_label(setting):
    """The row label of a walk setting, as in the report table."""
    names = {"cocitation": "Cocitation", "p3": "P3", "rp3beta": "RP3beta", "salsa": "Personalized SALSA",
             "ease": "EASE", "ials": "iALS"}
    options = {"beta": "beta", "restart": "restart", "lam": "lambda", "half_life": "half life", "factors": "factors",
               "reg": "lambda"}
    extra = ", ".join(f"{options[k]} {v}" for k, v in setting["options"].items())
    return names[setting["method"]] + (f", {extra}" if extra else "")


# ---------- recommendation results ----------

@pytest.mark.parametrize("method", METHODS)
def test_main_table_row(method):
    row = TABLE[method]
    cells = [f3(v) for pair in zip(row["ndcg"], row["hit"]) for v in pair]
    assert has_row(REPORT, [row["label"], *cells, f"{LATENCY[method]['p50_ms']:.1f}"])


PAIRED = {
    label: tuple(test["paired"][key] for test in TESTS)
    for label, key in (("Random walk $-$ cocitation", "walk_minus_cocitation"),
                       ("Cocitation $-$ PPR", "cocitation_minus_ppr"),
                       ("Cocitation $-$ content", "cocitation_minus_content"),
                       ("Rank fusion $-$ hybrid", "fusion_minus_hybrid"),
                       ("Rank fusion $-$ cocitation", "fusion_minus_cocitation"),
                       ("Learning to rank $-$ random walk", "ltr_minus_walk"),
                       ("Learning to rank $-$ rank fusion", "ltr_minus_fusion"))
}
SLIDE_PAIRED = ("Random walk $-$ cocitation", "Rank fusion $-$ hybrid", "Learning to rank $-$ random walk",
                "Learning to rank $-$ rank fusion")


@pytest.mark.parametrize("label", PAIRED)
def test_paired_table_row(label):
    assert has_row(REPORT, [label, *map(span, PAIRED[label])])


@pytest.mark.parametrize("label", SLIDE_PAIRED)
def test_slide_paired_table_marks_intervals_that_exclude_zero(label):
    values, intervals = [], []
    for d in PAIRED[label]:
        low, high = d["ci95"]
        values.append(rf"\textbf{{{signed(d['mean'])}}}" if low > 0 or high < 0 else signed(d["mean"]))
        intervals.append(rf"\ci{{{bound(low)}, {bound(high)}}}")
    assert has_row(SLIDES, [label, *values])
    assert " & ".join(intervals) in SLIDES


@pytest.mark.parametrize("suite, test", list(zip(SUITES, TESTS)), ids=SUITES)
def test_ltr_scores_match_the_app_path(suite, test):
    """The trained model's own test run and the app path through recommend() give the same scores."""
    assert test["summary"]["ltr"]["ndcg"] == LTR["test"][suite]["ndcg"]
    assert test["summary"]["ltr"]["hit"] == LTR["test"][suite]["hit"]
    assert test["paired"]["ltr_minus_fusion"] == LTR["test"][suite]["minus_fusion"]


# ---------- the random walk ----------

@pytest.mark.parametrize("setting", WALKS["settings"], ids=walk_label)
def test_walk_table_row(setting):
    assert has_row(REPORT, [walk_label(setting), f3(setting["validation"]), *(f3(setting[s]) for s in SUITES)])


def test_the_app_walk_is_the_setting_chosen_on_validation():
    best = max(WALKS["settings"][1:], key=lambda s: s["validation"])
    assert (best["method"], best["options"]) == ("p3", {"half_life": HALF_LIFE}) == \
        (WALKS["chosen"]["method"], WALKS["chosen"]["options"])
    assert [best[s] for s in SUITES] == TABLE["walk"]["ndcg"]
    assert [WALKS["settings"][0][s] for s in SUITES] == TABLE["cocitation"]["ndcg"]
    assert [WALKS["chosen_minus_cocitation"][s] for s in SUITES] == [t["paired"]["walk_minus_cocitation"] for t in TESTS]
    assert f"$h = {HALF_LIFE}$ years the half life" in REPORT
    assert f"P3 with a half life of {HALF_LIFE} years" in REPORT
    assert f"the {WALKS['validation_tasks']} tasks of the cut year 2018" in REPORT


def test_walk_claims():
    by = {walk_label(s): s for s in WALKS["settings"]}
    p3, r1, r2 = by["P3"], by["RP3beta, beta 0.25"], by["RP3beta, beta 0.5"]
    assert r2["validation"] < by["Cocitation"]["validation"]
    assert all(s["validation"] > by["Cocitation"]["validation"] for k, s in by.items()
               if k not in ("Cocitation", "RP3beta, beta 0.5"))
    assert (f"Dividing by popularity lowers P3 on validation, from {f3(p3['validation'])} to {f3(r1['validation'])} "
            f"with $\\beta = 0.25$ and to {f3(r2['validation'])} with $\\beta = 0.5$") in REPORT
    chosen = by[f"P3, half life {HALF_LIFE}"]
    assert chosen["validation"] > p3["validation"] and chosen["test2"] > p3["test2"] and chosen["test3"] < p3["test3"]
    assert (f"there P3 without the weight reaches {f3(p3['test3'])} and EASE {f3(by['EASE, lambda 20']['test3'])}, "
            f"against {f3(chosen['test3'])} for the chosen walk") in REPORT
    assert f3(max(s["test3"] for s in WALKS["settings"])) == f3(by["EASE, lambda 20"]["test3"])
    ease = max(s["validation"] for s in WALKS["settings"] if s["method"] == "ease")
    ials = max(s["validation"] for s in WALKS["settings"] if s["method"] == "ials")
    assert max(ease, ials) < p3["validation"]
    assert f"but EASE and iALS reach at most {f3(ease)} and {f3(ials)}, below P3" in REPORT
    lives = [s["validation"] for s in WALKS["settings"] if s["method"] == "p3" and "half_life" in s["options"]]
    assert len(lives) == 3 and f3(max(lives) - min(lives)) == "0.004"
    assert "the half lives 2, 4 and 8 differ by at most 0.004 on validation" in REPORT


@pytest.mark.parametrize("label", ["Cocitation", "P3"])
def test_slide_walk_table_row(label):
    setting = next(s for s in WALKS["settings"] if walk_label(s) == label)
    assert has_row(SLIDES, [label, f3(setting["validation"]), *(f3(setting[s]) for s in SUITES)])


def test_slide_walk_table_bolds_the_chosen_walk():
    chosen = next(s for s in WALKS["settings"] if walk_label(s) == f"P3, half life {HALF_LIFE}")
    cells = [rf"\textbf{{{f3(chosen['validation'])}}}", *(rf"\textbf{{{f3(chosen[s])}}}" for s in SUITES)]
    assert has_row(SLIDES, [rf"\textbf{{P3, half life {HALF_LIFE}}}", *cells])
    for label, row in (("RP3beta, $\\beta = 0.25$", "RP3beta, beta 0.25"),
                       ("SALSA, restart 0.5", "Personalized SALSA, restart 0.5"),
                       ("EASE, $\\lambda = 20$", "EASE, lambda 20"), ("iALS, 32 factors", "iALS, factors 32, lambda 1")):
        s = next(x for x in WALKS["settings"] if walk_label(x) == row)
        assert has_row(SLIDES, [label, f3(s["validation"]), *(f3(s[t]) for t in SUITES)])


# ---------- cut years and learners ----------

def cut_rows():
    yield ["Tasks", *(str(c["tasks"]) for c in CUTS.values())]
    yield ["Hidden references", *(str(c["hidden_edges"]) for c in CUTS.values())]
    yield ["Papers, edges in the cut graph",
           *(f"{c['historical_papers']:,}, {c['historical_edges']:,}" for c in CUTS.values())]
    for method in ("cocitation", "walk", "fusion", "ltr"):
        yield [METHODS[method], *(f3(c["summary"][method]["ndcg"]) for c in CUTS.values())]
    for label, key in (("Random walk $-$ cocitation", "walk_minus_cocitation"),
                       ("Learning to rank $-$ random walk", "ltr_minus_walk"),
                       ("Learning to rank $-$ rank fusion", "ltr_minus_fusion")):
        yield [label, *(span(c["paired"][key]) for c in CUTS.values())]


@pytest.mark.parametrize("cells", list(cut_rows()), ids=lambda cells: cells[0])
def test_cut_year_table_row(cells):
    assert has_row(REPORT, cells)


def test_cut_year_claims():
    later = (CUTS[2021], CUTS[2022])
    assert all(c["paired"]["ltr_minus_fusion"]["ci95"][0] > 0 for c in CUTS.values())
    assert all(c["paired"]["walk_minus_cocitation"]["ci95"][0] < 0 for c in later)
    assert all(c["summary"]["walk"]["ndcg"] > c["summary"]["cocitation"]["ndcg"] for c in CUTS.values())
    assert CUTS[2021]["paired"]["ltr_minus_walk"]["ci95"][0] < 0.0005
    assert CUTS[2022]["paired"]["ltr_minus_walk"]["ci95"][0] > 0
    assert f"Later cuts leave fewer test papers, {CUTS[2021]['tasks']} and {CUTS[2022]['tasks']}" in REPORT
    assert f"with {CUTS[2021]['tasks']} and {CUTS[2022]['tasks']} test papers, learning to rank still beats rank fusion" in SLIDES


LEARNER_LABELS = {"logistic": "Logistic regression", "hgb_no_ranks": "Gradient boosting, raw signals",
                  "hgb_no_embedding": "Gradient boosting, no embedding signals",
                  "hgb": "Gradient boosting, raw signals and ranks (app)", "xgb": "XGBoost classifier",
                  "xgb_rank": "XGBoost, ranking objective"}


@pytest.mark.parametrize("key", LEARNER_LABELS)
def test_learner_table_row(key):
    learner = LEARNERS[key]
    cells = [f3(learner["validation_ndcg"]), *(f3(learner["test"][s]["ndcg"]) for s in SUITES)]
    assert has_row(REPORT, [LEARNER_LABELS[key], *cells])


def test_app_learner_is_the_shipped_model():
    hgb = LEARNERS["hgb"]
    assert hgb["validation_ndcg"] == LTR["validation_ndcg"]
    assert all(hgb["test"][s]["ndcg"] == LTR["test"][s]["ndcg"] for s in SUITES)
    assert max(LEARNERS, key=lambda k: LEARNERS[k]["validation_ndcg"]) == "hgb"


def test_learner_claims():
    hgb, raw = LEARNERS["hgb"], LEARNERS["hgb_no_ranks"]
    assert all(raw["test"][s]["ndcg"] < hgb["test"][s]["ndcg"] for s in SUITES)
    assert f"drops from {f3(hgb['validation_ndcg'])} to {f3(raw['validation_ndcg'])} on validation" in REPORT
    xgb = {LEARNERS[k]["validation_ndcg"] for k in ("xgb", "xgb_rank")}
    assert len({f3(v) for v in xgb}) == 1 and f"scores {f3(xgb.pop())} on validation with either objective" in REPORT
    for key in ("xgb", "xgb_rank"):
        assert all(LEARNERS[key]["test"][s]["minus_hgb"]["ci95"][0] < 0 < LEARNERS[key]["test"][s]["minus_hgb"]["ci95"][1]
                   for s in SUITES)
    rank = ", ".join(span(LEARNERS["xgb_rank"]["test"][s]["minus_hgb"]) for s in SUITES[:2])
    assert f"the differences are {rank} and {span(LEARNERS['xgb_rank']['test']['test3']['minus_hgb'])}" in REPORT
    logistic = LEARNERS["logistic"]["test"]["test3"]["minus_hgb"]
    assert logistic["ci95"][1] < 0 and f"where the difference is {span(logistic)}" in REPORT
    plain = LEARNERS["hgb_no_embedding"]
    assert f"Without the two embedding signals it reaches {f3(plain['validation_ndcg'])} on validation" in REPORT
    loss = [span(plain["test"][s]["minus_hgb"]) for s in SUITES]
    assert f"the differences from the app model are {loss[0]}, {loss[1]} and {loss[2]}" in REPORT
    gain = [plain["test"][s]["minus_fusion"] for s in SUITES[:2]]
    assert all(d["ci95"][0] > 0 for d in gain)
    assert f"the model still beats rank fusion by {span(gain[0])} and {span(gain[1])} on Tests 1 and 2" in REPORT
    best = max(LEARNERS, key=lambda k: LEARNERS[k]["test"]["test3"]["ndcg"])
    assert best == "xgb_rank" and f"Its {f3(LEARNERS[best]['test']['test3']['ndcg'])} on Test 3 is the best" in REPORT


def test_training_setup_is_described():
    per_cut = LTR["tasks_per_cutoff"]
    p = LTR["params"]
    assert len(SIGNALS) == 11 and "eleven signals" in REPORT and "Eleven signals" in SLIDES
    assert f"The candidates are the {POOL} best papers of the hybrid" in REPORT
    assert f"This gives {sum(per_cut.values()):,} tasks" in REPORT
    assert f"compared learners on the {per_cut[str(LTR['validation_cutoff'])]} tasks of the cut year 2018" in REPORT
    assert (f"with {p['max_iter']} iterations, learning rate {p['learning_rate']}, at most {p['max_leaf_nodes']} leaves "
            f"per tree, at least {p['min_samples_leaf']} samples per leaf and an L2 penalty of "
            f"{p['l2_regularization']}") in REPORT
    assert f"Trained on {sum(per_cut.values()):,} tasks" in SLIDES


# ---------- language models ----------

def ranker_rows():
    fusion_ms, ltr_ms = f"{LATENCY['fusion']['p50_ms']:.0f} ms", f"{LATENCY['ltr']['p50_ms']:.0f} ms"

    def row(label, per_suite, time):
        return [label, *(f3(per_suite[s]["ndcg"]) for s in SUITES), time]

    def seconds(result):
        return f"{result['seconds_per_request']['p50']:.2f} s"

    yield row("Rank fusion order", {s: LLM20["baselines"][s]["fusion"] for s in SUITES}, fusion_ms)
    yield row("Learning to rank", {s: LLM20["baselines"][s]["ltr_pool"] for s in SUITES}, ltr_ms)
    for size, label in (("0.5b", "SLM 0.5B"), ("1.5b", "SLM 1.5B")):
        yield row(label, slm(SLM20, size)["suites"], seconds(slm(SLM20, size)))
    yield row("LLM, text only", LLM20["suites"], seconds(LLM20))
    yield row("LLM, with citation evidence", GRAPH20["suites"], seconds(GRAPH20))
    yield row("Learning to rank", {s: GRAPH100["baselines"][s]["ltr_pool"] for s in SUITES}, ltr_ms)
    for size, label in (("0.5b", "SLM 0.5B"), ("1.5b", "SLM 1.5B")):
        yield row(label, slm(SLM100, size)["suites"], seconds(slm(SLM100, size)))
    yield row("LLM, with citation evidence", GRAPH100["suites"], seconds(GRAPH100))


@pytest.mark.parametrize("cells", list(ranker_rows()), ids=lambda cells: " ".join(cells[:2]))
def test_ranker_table_row(cells):
    assert has_row(REPORT, cells)


def test_rankers_saw_the_same_candidates_and_none_won():
    def baselines(result):
        return {s: {k: v for k, v in result["baselines"][s].items() if k != "tasks"} for s in SUITES}

    assert baselines(LLM20) == baselines(GRAPH20) == baselines(SLM20)
    assert baselines(GRAPH100) == baselines(SLM100)
    verdicts = [r["beats_ltr"] for r in (LLM20, GRAPH20, GRAPH100)]
    verdicts += [m["beats_ltr"] for r in (SLM20, SLM100) for m in r["models"].values()]
    assert not any(v for verdict in verdicts for v in verdict.values())
    assert LLM20["seeds_shown"] == 30 and "titles of up to 30 saved papers" in REPORT


def test_language_model_claims():
    text_only = ", ".join(span(LLM20["suites"][s]["minus_ltr_pool"]) for s in SUITES[:2])
    assert f"by {text_only} and {span(LLM20['suites']['test3']['minus_ltr_pool'])}" in REPORT
    graph = [GRAPH100["suites"][s]["minus_ltr_pool"] for s in SUITES]
    assert all(d["ci95"][0] < 0 < d["ci95"][1] for d in graph)
    assert f"the differences are {span(graph[0])}, {span(graph[1])} and {span(graph[2])}, all within noise" in REPORT
    assert f"it reaches {three([GRAPH100['suites'][s]['ndcg'] for s in SUITES])}" in REPORT
    seconds, ms = f"{GRAPH100['seconds_per_request']['p50']:.0f}", f"{LATENCY['ltr']['p50_ms']:.0f}"
    assert f"takes about {seconds} seconds, against {ms} milliseconds" in REPORT
    assert f"needs {seconds} seconds per request instead of {ms} milliseconds" in REPORT
    assert all(GRAPH100["suites"][s]["ndcg"] > GRAPH20["suites"][s]["ndcg"] for s in SUITES)
    pool = [GRAPH100["baselines"][s]["ltr_pool"]["ndcg"] > LLM20["baselines"][s]["ltr_pool"]["ndcg"] for s in SUITES]
    assert pool == [True, True, False]
    assert "The longer lists help the LLM in all three tests and learning to rank on Tests 1 and 2" in REPORT
    differences = ", ".join(signed(d["mean"]) for d in graph[:2])
    assert f"Its differences from learning to rank are {differences} and {signed(graph[2]['mean'])}" in SLIDES
    pool20 = [percent(LLM20["baselines"][s]["pool_recall"]) for s in SUITES]
    pool100 = [percent(GRAPH100["baselines"][s]["pool_recall"]) for s in SUITES]
    assert (f"the first 20 candidates of rank fusion hold {pool20[0]}, {pool20[1]} and {pool20[2]} of the hidden "
            f"papers, and the first 100 hold {pool100[0]}, {pool100[1]} and {pool100[2]}") in REPORT


# ---------- claims in the text ----------

def result_claims():
    yield f"with nDCG@10 of {three(TABLE['walk']['ndcg'])}"
    yield f"reaches {three(TABLE['ltr']['ndcg'])}, ahead of the walk on Tests 1 and 2 and behind it on Test 3"
    yield "It beats personalized PageRank by " + three([d["mean"] for d in PAIRED["Cocitation $-$ PPR"]])
    yield "content similarity by " + three([d["mean"] for d in PAIRED["Cocitation $-$ content"]])
    yield "by " + three([d["mean"] for d in PAIRED["Rank fusion $-$ hybrid"]])
    ltr_fusion, ltr_walk = PAIRED["Learning to rank $-$ rank fusion"], PAIRED["Learning to rank $-$ random walk"]
    yield (f"Learning to rank beats rank fusion by {f3(ltr_fusion[0]['mean'])} and {f3(ltr_fusion[1]['mean'])} on "
           f"Tests 1 and 2, and by {f3(ltr_fusion[2]['mean'])} on Test 3, where the interval just includes zero")
    yield (f"It beats the walk on Tests 1 and 2, by {f3(ltr_walk[0]['mean'])} and {f3(ltr_walk[1]['mean'])}, and loses "
           f"to it on Test 3, by {f3(-ltr_walk[2]['mean'])}")
    hits = [f"{round(100 * h)}\\%" for h in TABLE["ltr"]["hit"]]
    walk = [f"{round(100 * h)}\\%" for h in TABLE["walk"]["hit"]]
    yield f"{hits[0]}, {hits[1]} and {hits[2]} of the tasks, against {walk[0]}, {walk[1]} and {walk[2]} for the walk"
    yield f"Personalized PageRank is strong on Test 3 ({f3(TABLE['ppr']['ndcg'][2])})"
    yield f"weak on Test 2 ({f3(TABLE['ppr']['ndcg'][1])})"
    yield f"Content similarity is weak on Test 3 ({f3(TABLE['content']['ndcg'][2])})"
    yield f"beats personalized PageRank on Test 2 ({f3(TABLE['content']['ndcg'][1])})"
    yield f"Its Hit@10 on Test 2 is {f3(TABLE['popular']['hit'][1])}, above content similarity at {f3(TABLE['content']['hit'][1])}"
    yield f"For {FUTURE['found_only_by_newer_papers']} of the {FUTURE['hidden_links_found']} hidden links"
    yield (f"moves cocitation from {f3(TABLE['cocitation']['ndcg'][2])} to "
           f"{f3(FUTURE['cocitation_ndcg_with_older_papers_only'])}")


def test_signal_order_claims():
    ndcg = {m: TABLE[m]["ndcg"] for m in METHODS}
    classic = ("popular", "content", "ppr", "cocitation")
    assert all(max(classic, key=lambda m: ndcg[m][t]) == "cocitation" for t in range(3))
    assert all(min(METHODS, key=lambda m: ndcg[m][t]) == "popular" for t in range(3))
    assert f3(ndcg["popular"][1]) == f3(ndcg["ppr"][1])
    assert all(ndcg["walk"][t] > ndcg["fusion"][t] for t in range(3))
    assert ndcg["hybrid"][0] > max(ndcg["content"][0], ndcg["ppr"][0]) and ndcg["hybrid"][2] < ndcg["ppr"][2]
    assert ndcg["walk"][2] > ndcg["ltr"][2] and all(ndcg["ltr"][t] > ndcg["walk"][t] for t in range(2))


def opinion_claims():
    opinion = RESULTS["opinion"]
    by = {s["method"]: s for s in opinion["summary"]}
    lr, lexicon, majority = by["tfidf_logreg"], by["aspect_lexicon"], by["majority"]
    low, high = lr["macro_f1_ci95"]
    yield f"macro F1 of {f3(lr['macro_f1'])} [{f3(low)}, {f3(high)}] and accuracy {f3(lr['accuracy'])}"
    yield (f"The aspect rules reach {f3(lexicon['macro_f1'])} with our words and "
           f"{f3(by['aspect_lexicon_hu_liu']['macro_f1'])} with the lexicon of Hu and Liu")
    dev = opinion["lexicon_dev_macro_f1"]
    assert dev["hu_liu"] < dev["ours"]
    yield f"does worse on the development reviews, with macro F1 {f3(dev['hu_liu'])} against {f3(dev['ours'])}"
    words = [sum(1 for w in (ROOT / "data/opinion_lexicon" / name).read_text(encoding="utf8").splitlines()
                 if w.strip() and not w.startswith(";")) for name in ("positive-words.txt", "negative-words.txt")]
    yield f"with {words[0]:,} positive and {words[1]:,} negative words of general English"
    yield f"most common label {f3(majority['macro_f1'])}"
    yield f"development reviews was {f3(opinion['dev_macro_f1'])}"
    yield f"with macro F1 of {f3(lr['macro_f1'])}"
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
    sizes, papers = opinion["split_sizes"], opinion["paper_counts"]
    yield f"leaves {sum(sizes.values()):,} reviews"
    yield (f"{sizes['train']:,} training, {sizes['dev']} development and {sizes['test']} test reviews, "
           f"from {papers['train']}, {papers['dev']} and {papers['test']} papers")
    reviewed = sum(papers.values())
    isolated = RESULTS["graph"]["isolated_sources"]["PeerRead"]
    yield f"{isolated} of the {reviewed} reviewed papers have no citation links in the corpus"
    assert len(REVIEWED) == reviewed
    yield f"It reads the peer reviews of the {reviewed} papers that have them"
    yield f"Only the {reviewed} papers of PeerRead's ICLR 2017 set have reviews"
    yield f"but {isolated} of the {reviewed} papers with reviews have no citation links in our data"
    shown = [pid for test in TESTS for o in test["observations"] for pid in o["methods"]["ltr"]["top10"]]
    yield f"In the three tests, {sum(p in REVIEWED for p in shown)} of the {len(shown):,} suggestions of learning to rank has reviews"


def search_and_speed_claims():
    by = {s["method"]: s for s in RESULTS["retrieval"]["summary"]}
    bm25, tfidf = by["bm25"], by["tfidf"]
    yield (f"BM25 \\citep{{robertson2009}} reaches nDCG@10 of {f3(bm25['ndcg_at_10'])} "
           f"[{f3(bm25['ndcg_at_10_ci95'][0])}, {f3(bm25['ndcg_at_10_ci95'][1])}] and MAP {f3(bm25['map'])}")
    yield (f"against {f3(tfidf['ndcg_at_10'])} [{f3(tfidf['ndcg_at_10_ci95'][0])}, {f3(tfidf['ndcg_at_10_ci95'][1])}] "
           f"and {f3(tfidf['map'])} for TF-IDF")
    paired, prefix = RESULTS["retrieval"]["paired_ndcg_at_10"], RESULTS["retrieval"]["query_prefix_train_ndcg_at_10"]
    assert prefix["none"] >= prefix["model_card"], "the app embeds queries without the prefix"
    for method in ("embedding", "bm25_embedding"):
        low, high = by[method]["ndcg_at_10_ci95"]
        yield f"{f3(by[method]['ndcg_at_10'])} [{f3(low)}, {f3(high)}]"
    yield f"{span(paired['embedding_minus_bm25'])} over BM25"
    yield f"within noise of the embedding alone at {span(paired['merged_minus_embedding'])}"
    yield (f"on the {prefix['claims']} training claims it scored {f3(prefix['model_card'])} against "
           f"{f3(prefix['none'])} without it")
    mmr = {(r["method"], r["weight"]): r for r in RANDOM["diversity"]}
    assert f3(mmr["walk", 0]["ndcg"]) == f3(TABLE["walk"]["ndcg"][2]) and f3(mmr["ltr", 0]["ndcg"]) == f3(TABLE["ltr"]["ndcg"][2])
    yield (f"With $\\lambda = 0.15$ it rises from {f3(mmr['walk', 0]['diversity'])} to {f3(mmr['walk', 0.15]['diversity'])} "
           f"for the walk and from {f3(mmr['ltr', 0]['diversity'])} to {f3(mmr['ltr', 0.15]['diversity'])} for learning to "
           f"rank, and nDCG@10 changes by {span(mmr['walk', 0.15]['minus_no_mmr'])} and "
           f"{span(mmr['ltr', 0.15]['minus_no_mmr'])}")
    yield (f"With $\\lambda = 0.3$ diversity reaches {f3(mmr['walk', 0.3]['diversity'])} and "
           f"{f3(mmr['ltr', 0.3]['diversity'])}, and nDCG@10 of learning to rank changes by "
           f"{span(mmr['ltr', 0.3]['minus_no_mmr'])}")
    coverage = [100 * r["coverage"] for r in RANDOM["diversity"]]
    yield f"stays between {min(coverage):.2f}\\% and {max(coverage):.2f}\\%"
    lat = {x["method"]: x for x in RESULTS["latency"]["summary"]}
    yield (f"takes {lat['bm25']['p50_ms']:.1f} ms at the median with BM25 and {lat['bm25_embedding']['p50_ms']:.1f} ms "
           "with the merged search")
    yield ("A recommendation takes {:.1f} ms at the median and {:.1f} ms at the 95th percentile with the walk, and "
           "{:.1f} and {:.1f} ms with learning to rank").format(LATENCY["walk"]["p50_ms"], LATENCY["walk"]["p95_ms"],
                                                               LATENCY["ltr"]["p50_ms"], LATENCY["ltr"]["p95_ms"])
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
    yield f"{g['papers']:,} papers on AI and machine learning with {g['edges']:,} citation links"
    yield f"The result is {CATALOG['papers']:,} papers, {CATALOG['abstracts']:,} of them with an abstract"
    yield f"A check of the {ROBOTS['urls']} URLs of the final crawl against the robots.txt of their hosts finds none"
    yield f"a catalog of {CATALOG['papers']:,} papers from eight AI conferences"
    yield f"{CATALOG['papers']:,} in the catalog; an app"
    yield f"OpenAlex API for AAAI and missing fields & {CATALOG['papers']:,} papers"
    hosts = {}
    for url in {u for source in MANIFEST["sources"] for u in source.get("urls", [])}:
        host = url.split("/")[2]
        hosts[host] = hosts.get(host, 0) + 1
    pages = sum(n for h, n in hosts.items() if h not in ("api.openalex.org", "raw.githubusercontent.com"))
    yield (f"Crawl of {pages} HTML pages with the official paper lists of ICLR, NeurIPS, ICML and CVPR, "
           f"{hosts['raw.githubusercontent.com']} XML files of the ACL Anthology for ACL, EMNLP and NAACL, and "
           f"{hosts['api.openalex.org']} pages of the OpenAlex API")
    yield (f"{g['sources']['OpenAlex']:,} harvested through the OpenAlex API, and {g['sources']['PeerRead']} from the "
           "PeerRead data set")
    yield f"A search in the conference catalog of {CATALOG['papers']:,} papers"
    yield f"changed the catalog from 129,596 papers to {CATALOG['papers']:,}"
    yield (f"The graph keeps only the {TEMPORAL['historical_papers']:,} papers published up to 2020, with "
           f"{TEMPORAL['historical_edges']:,} edges")
    yield f"Each of the {TEMPORAL['tasks']} papers"
    yield f"{TEMPORAL['hidden_edges']} in total"
    yield f"For {AUTHOR['authors']} authors"
    yield f"median size of {AUTHOR['median_library']:.0f}"
    yield f"{AUTHOR['targets']:,} in total"
    yield f"{RANDOM['tasks']} papers lose {RANDOM['hidden_links']} random citation links"
    yield f"Test 3 hides {RANDOM['hidden_links']} random links"


def arxiv_claims():
    check, missing = ARXIV["check_set"], ARXIV["without_abstract"]
    assert check["correct"] == check["matched"] and missing["abstracts_filled"] == ARXIV_TEST1["abstracts_filled"]
    yield f"abstracts from the arXiv API for {missing['abstracts_filled']} papers that had none"
    yield f"Atom XML & {ARXIV['matched']} papers"
    yield (f"On a check set of {check['papers']} papers whose arXiv identifier OpenAlex gives, the crawler matched "
           f"{check['matched']}, all to the right identifier, so precision is {f3(check['precision'])} and recall "
           f"{f3(check['recall'])}")
    yield (f"Among the {missing['papers']} papers without an abstract, it found {missing['matched']} on arXiv and "
           "filled their abstracts")
    yield (f"For {missing['no_result']} the API returned no result, for {missing['other_titles']} only results with "
           f"other titles, and for {missing['same_title_other_authors']} a result with the same title by other authors")
    yield f"The arXiv crawler finds {missing['abstracts_filled']} of these abstracts"
    yield f"OpenAlex gave no abstract for {missing['papers']} papers of the corpus"
    deltas = ARXIV_TEST1["arxiv_minus_snapshot"]
    assert max(abs(d["mean"]) for d in deltas.values()) <= 0.004
    assert [m for m, d in deltas.items() if d["ci95"][0] > 0] == ["fusion"]
    yield f"When we fill in the {ARXIV_TEST1['abstracts_filled']} abstracts and rerun Test 1"
    yield f"at {span(deltas['fusion'])}"


@pytest.mark.parametrize("claim", [*result_claims(), *opinion_claims(), *search_and_speed_claims(),
                                   *data_and_graph_claims(), *arxiv_claims()])
def test_report_quotes_artifact(claim):
    assert claim in REPORT, f"report/main.tex should say {claim!r}; rerun the script or update the text"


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
    swaps = [(t, a, b) for t in range(3) for i, a in enumerate(order("ndcg", t)) for b in order("ndcg", t)[i + 1:]
             if p[b][t] > p[a][t]]
    assert sorted(swaps) == [(1, "ppr", "popular"), (1, "walk", "fusion"), (2, "cocitation", "ltr")]
    assert "P@10 differs in three places" in REPORT
    assert f"than cocitation, {f3(p['ltr'][2])} against {f3(p['cocitation'][2])}" in REPORT
    assert f"rank fusion passes the walk, {f3(p['fusion'][1])} against {f3(p['walk'][1])}" in REPORT
    assert f"popularity passes personalized PageRank, {f3(p['popular'][1])} against {f3(p['ppr'][1])}" in REPORT
    hidden = [len(t["targets"]) for t in TEMPORAL["observations"]]
    assert f"{sum(hidden) / len(hidden):.1f} on average in Test 1" in REPORT
    best = [sum(min(len(t.get("targets", t.get("relevant", []))), 10) / 10 for t in x["observations"])
            / len(x["observations"]) for x in TESTS]
    assert f"A perfect list would reach {f3(best[0])} on Test 1, {f3(best[1])} on Test 2 and {f3(best[2])} on Test 3" in REPORT
    assert f"P@10 of only {three(best)}" in SLIDES


@pytest.mark.parametrize("community", RESULTS["graph"]["community_summaries"], ids=lambda c: str(c["size"]))
def test_community_table_row(community):
    title = community["central"]["title"].replace(" - ", ": ")
    assert has_row(REPORT, [str(community["size"]), ", ".join(community["terms"]), title])


WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight"}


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


# ---------- slides ----------

def slide_claims():
    hits = TABLE["ltr"]["hit"]
    yield f"Learning to rank is the best on Tests 1 and 2, with Hit@10 of {f3(hits[0])} and {f3(hits[1])}"
    gains = ", ".join(signed(d["mean"]) for d in PAIRED["Random walk $-$ cocitation"][:2])
    yield f"the walk beats cocitation by {gains} and {signed(PAIRED['Random walk $-$ cocitation'][2]['mean'])}"
    by = {s["method"]: s for s in RESULTS["opinion"]["summary"]}
    yield f"\\bigmetric{{{f3(by['tfidf_logreg']['macro_f1'])}}}"
    yield f"Aspect rules {f3(by['aspect_lexicon']['macro_f1'])}, with the Hu and Liu lexicon {f3(by['aspect_lexicon_hu_liu']['macro_f1'])}"
    papers = RESULTS["opinion"]["paper_counts"]
    yield f"{RESULTS['graph']['isolated_sources']['PeerRead']} of the {sum(papers.values())} reviewed papers have no citation links"
    yield f"\\bigmetric{{{RESULTS['opinion']['split_sizes']['train'] + RESULTS['opinion']['split_sizes']['dev'] + RESULTS['opinion']['split_sizes']['test']:,}}}"
    yield f"Eight topic queries, {g_sources()['OpenAlex']:,} papers"
    yield f"{g_sources()['PeerRead']} ICLR 2017 papers and their reviews"
    g = RESULTS["graph"]
    yield f"{g['communities']} communities, modularity {f3(g['modularity'])}"
    yield f"(Spearman {f3(g['pagerank_indegree_spearman'])})"
    yield f"\\bigmetric{{{g['papers']:,}}}"
    yield f"\\bigmetric{{{g['edges']:,}}}"
    yield f"\\bigmetric{{{CATALOG['papers']:,}}}"
    yield f"None of the {ROBOTS['urls']} catalog URLs is disallowed by robots.txt"
    missing = ARXIV["without_abstract"]
    yield f"Title search for {missing['papers']} papers without an abstract. Found {missing['abstracts_filled']}."
    yield f"\\bigmetric{{{TEMPORAL['tasks']}}}"
    yield f"\\bigmetric{{{AUTHOR['authors']}}}"
    yield f"\\bigmetric{{{RANDOM['hidden_links']}}}"
    yield f"with learning to rank, in {LATENCY['ltr']['p50_ms']:.0f} ms"
    yield f"in {LATENCY['ltr']['p50_ms']:.0f} ms. A language model"
    rating = {r["method"]: r for r in RESULTS["opinion"]["rating"]["summary"]}
    yield f"\\bigmetric{{{f3(rating['tfidf_ridge']['rmse'])}}}"
    yield f"Mean score: RMSE {f3(rating['train_mean']['rmse'])}"


def g_sources():
    return RESULTS["graph"]["sources"]


@pytest.mark.parametrize("method", METHODS)
def test_slide_results_table_row(method):
    """The slide table bolds the best nDCG@10 of each test."""
    cells = []
    for t, value in enumerate(TABLE[method]["ndcg"]):
        best = max(TABLE[m]["ndcg"][t] for m in METHODS)
        cells.append(rf"\textbf{{{f3(value)}}}" if value == best else f3(value))
    assert has_row(SLIDES, [TABLE[method]["label"], *cells])


def test_slide_language_model_table():
    ms = f"{LATENCY['ltr']['p50_ms']:.0f} ms"
    assert has_row(SLIDES, ["Learning to rank", *(f3(GRAPH100["baselines"][s]["ltr_pool"]["ndcg"]) for s in SUITES), ms])
    big = slm(SLM100, "1.5b")
    assert has_row(SLIDES, ["SLM, Qwen2.5 1.5B, one paper at a time", *(f3(big["suites"][s]["ndcg"]) for s in SUITES),
                            f"{big['seconds_per_request']['p50']:.2f} s"])
    assert has_row(SLIDES, ["LLM, GLM 5.3 Flash, with citation evidence",
                            *(f3(GRAPH100["suites"][s]["ndcg"]) for s in SUITES),
                            f"{GRAPH100['seconds_per_request']['p50']:.2f} s"])


@pytest.mark.parametrize("claim", list(slide_claims()))
def test_slides_quote_artifact(claim):
    assert claim in SLIDES, f"slides/main.tex should say {claim!r}"


def test_robots_audit_covers_the_current_crawl():
    manifest = json.loads((ROOT / "data/conferences/manifest.json").read_text())
    urls = {u for source in manifest["sources"] for u in source.get("urls", [])}
    assert ROBOTS["urls"] == len(urls) and ROBOTS["disallowed"] == []
    assert CATALOG["papers"] == manifest["papers"] and CATALOG["source_sha256"] == manifest["sha256"]
    assert not any("/static/" in u for u in urls)
    assert ROBOTS["api_endpoints"]["https://export.arxiv.org/api/query"] is False  # the report explains this case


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


# ---------- writing rules ----------

@pytest.mark.parametrize("path", ["report/main.tex", "slides/main.tex", "README.md", "RESULTS.md"])
def test_documents_use_no_long_dashes(path):
    text = (ROOT / path).read_text()
    assert "\u2014" not in text and "\u2013" not in text
    prose = [line for line in text.splitlines() if r"\draw" not in line and not line.lstrip().startswith("|")]
    assert not any(" -- " in line or "---" in line for line in prose)


def prose(text):
    """The text a reader sees: no comments, file names or URLs."""
    text = re.sub(r"(?<!\\)%.*", "", text)
    files = r"\\(includegraphics|input|graphicspath|bibliography|bibliographystyle|usepackage|url)"
    return re.sub(files + r"(\[[^]]*\])?\{(?:[^{}]|\{[^{}]*\})*\}", "", text)


# Hyphenated names that the documents may use; every other hyphenated word is a compound to write without the hyphen.
NAMES = {"TF-IDF", "bge-small", "bge-small-en-v1.5", "scikit-learn", "SHA-256", "Zero-Shot", "User-Agent",
         "Human-level"}  # the last is a paper title


@pytest.mark.parametrize("text", [REPORT, SLIDES], ids=["report", "slides"])
def test_documents_write_compounds_without_hyphens(text):
    words = {w.rstrip(".") for w in re.findall(r"[A-Za-z][\w.]*(?:-[\w.]+)+", prose(text))} - NAMES
    assert not words, f"write these without a hyphen: {sorted(words)}"


@pytest.mark.parametrize("text", [REPORT, SLIDES], ids=["report", "slides"])
def test_documents_name_no_file_paths(text):
    found = re.findall(r"\b(?:artifacts|scripts|researchlens|tests|data)/\S*|\w+\.(?:py|json|jsonl|npz|pkl)\b", prose(text))
    assert not found, f"the documents should not name files: {found}"
