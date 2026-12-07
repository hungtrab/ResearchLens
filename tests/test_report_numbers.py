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
LLM20, GRAPH20, GRAPH100 = load("llm_ranker.json"), load("llm_ranker_graph.json"), load("llm_ranker_graph_pool100.json")
SLM20, SLM100 = load("slm_ranker.json"), load("slm_ranker_pool100.json")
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
    "Rank fusion $-$ hybrid": (TEMPORAL["paired_fusion_minus_hybrid"], AUTHOR["paired_fusion_minus_hybrid"],
                               HOLDOUT["paired"]["fusion_minus_hybrid"]),
    "Rank fusion $-$ cocitation": (TEMPORAL["paired_fusion_minus_cocitation"], AUTHOR["paired_fusion_minus_cocitation"],
                                   HOLDOUT["paired"]["fusion_minus_cocitation"]),
    "Decision model $-$ rank fusion": tuple(DECISION["test"][s]["minus_fusion"] for s in SUITES),
    "Decision model + topic $-$ rank fusion": tuple(TOPIC["test"][s]["minus_fusion"] for s in SUITES),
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


def test_decision_model_scores_match_the_app_path():
    """The trained model's own test run and the app path through recommend() give the same scores."""
    assert TEMPORAL["paired_decision_minus_fusion"] == DECISION["test"]["E2"]["minus_fusion"]
    assert TEMPORAL["paired_decision_topic_minus_fusion"] == TOPIC["test"]["E2"]["minus_fusion"]
    assert TEMPORAL["summary"]["decision"]["ndcg"] == DECISION["test"]["E2"]["ndcg"]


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
        yield [label, *(span(c[f"paired_{key}"]) for c in CUTS.values())]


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
    bold = [rf"\textbf{{{c}}}" for c in [LEARNER_LABELS[key], *cells]]
    assert has_row(SLIDES, [LEARNER_LABELS[key], *cells]) or has_row(SLIDES, bold)


def test_app_learner_is_the_shipped_model():
    hgb = LEARNERS["hgb"]
    assert hgb["validation_ndcg"] == DECISION["validation_ndcg"]
    assert all(hgb["test"][s]["ndcg"] == DECISION["test"][s]["ndcg"] for s in SUITES)


def test_xgboost_differences_are_quoted():
    spans = [span(LEARNERS["xgb"]["test"][s]["minus_hgb"]) for s in SUITES]
    assert all(s.lstrip("+") in REPORT for s in spans)
    assert ", ".join(spans) in SLIDES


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
    yield f"(Spearman correlation {f3(g['pagerank_indegree_spearman'])})"
    yield f"({f3(g['pagerank_external_citations_spearman'])})"
    yield f"The result is {CATALOG['papers']:,} papers, {CATALOG['abstracts']:,} of them with an abstract"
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
    yield f"by {span(TEMPORAL['paired_cocitation_minus_ppr']).lstrip('+')}"
    yield f"by {span(AUTHOR['paired_cocitation_minus_content']).lstrip('+')}"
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


@pytest.mark.parametrize("claim", [*result_claims(), *opinion_claims(), *search_and_diversity_claims(),
                                   *data_and_graph_claims()])
def test_report_quotes_artifact(claim):
    assert claim in REPORT, f"report/main.tex should say {claim!r}; rerun the script or update the text"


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
    yield f"\\bigmetric{{{TEMPORAL['tasks']}}}"
    yield f"\\bigmetric{{{AUTHOR['authors']}}}"
    yield f"\\bigmetric{{{RESULTS['recommendation']['masked_edges']}}}"
    yield f"{CUTS[2021]['tasks']} and {CUTS[2022]['tasks']} test papers"
    yield f"{sum(DECISION['tasks_per_cutoff'].values()):,} tasks"
    yield f"in {LATENCY['decision_topic']['p50_ms']:.0f} ms"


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
