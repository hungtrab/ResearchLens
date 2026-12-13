"""Every number in the final report and the slides must come from a saved result file.

Each table row is rebuilt from artifacts/ and must appear whole, so a wrong cell cannot hide behind the same value
quoted elsewhere. When a script is rerun and a number moves, these tests name the text that needs updating. The last
tests check the writing rules of the documents."""
import json
import math
import re
from collections import Counter
from pathlib import Path

import pytest

from researchlens.evaluation import METHODS, results_table
from researchlens.ltr import POOL, SIGNALS
from researchlens.mining import HALF_LIFE
from scripts.results_md import render

ROOT = Path(__file__).resolve().parents[1]
# Bold marks the best value of a column; the checks compare the numbers without it.
REPORT = re.sub(r"\\textbf\{([^{}]*)\}", r"\1", (ROOT / "report/main.tex").read_text())
SLIDES = (ROOT / "slides/main.tex").read_text()
SUITES = ("test1", "test2", "test3")


def load(name):
    return json.loads((ROOT / "artifacts" / name).read_text())


TEMPORAL, AUTHOR, RANDOM = load("temporal_recovery.json"), load("author_next.json"), load("random_split.json")
TESTS = (TEMPORAL, AUTHOR, RANDOM)
CUTS = {2020: TEMPORAL, 2021: load("temporal_recovery_2021.json"), 2022: load("temporal_recovery_2022.json")}
FRESH = load("temporal_recovery_fresh_2026.json")  # Test 1 on papers of 2026, fixed before they were fetched
LTR, LEARNERS, WALKS = load("ltr_model.json"), load("ltr_learners.json")["learners"], load("walk_selection.json")
LATENCY = load("latency_recommend.json")["summary"]
RESULTS, CATALOG, FUTURE = load("results.json"), load("catalog_results.json"), load("future_cociting.json")
ROBOTS = load("robots_audit.json")
ARXIV, ARXIV_TEST1 = load("arxiv_crawl.json"), load("temporal_recovery_arxiv.json")
LLM, SLM = load("llm_ranker_graph_pool100.json"), load("slm_ranker_pool100.json")
PERIODS = RANDOM["by_period"]
TABLE = {row["method"]: row for row in results_table(ROOT / "artifacts")}
MANIFEST = json.loads((ROOT / "data/conferences/manifest.json").read_text())
PAPERS = [json.loads(line) for line in (ROOT / "data/papers.jsonl").open() if line.strip()]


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


def negated(d):
    """The same paired difference taken the other way round."""
    return dict(mean=-d["mean"], ci95=[-d["ci95"][1], -d["ci95"][0]])


def three(values):
    return f"{f3(values[0])}, {f3(values[1])} and {f3(values[2])}"


def percent(x):
    return f"{100 * x:.0f}\\%"


def has_row(text, cells):
    """True when the cells appear in this order as one complete table row."""
    return re.search(re.escape(" & ".join(cells)) + r"\s*\\\\", text) is not None




def shared_titles():
    """Titles that more than one record of the corpus carries, and how many records carry them."""
    from researchlens.catalog import title_key
    counts = Counter(title_key(p["title"]) for p in PAPERS)
    shared = [n for n in counts.values() if n > 1]
    return len(shared), sum(shared)


SHARED_TITLES, SHARED_RECORDS = shared_titles()
CATALOG_FIELDS = json.loads((ROOT / "artifacts/catalog_fields.json").read_text())
GRAPH_STRUCTURE = json.loads((ROOT / "artifacts/graph_structure.json").read_text())
VERSIONS = json.loads((ROOT / "artifacts/merged_versions.json").read_text())
VERSIONS_TEST1 = json.loads((ROOT / "artifacts/temporal_recovery_versions.json").read_text())
DROPPED = json.loads((ROOT / "data/provenance.json").read_text())["dropped_without_authors"]


def slm(result, size):
    return next(m for name, m in result["models"].items() if f"-{size}-" in name)


def walk_label(setting):
    """The row label of a walk setting, as in the report table."""
    names = {"cocitation": "Cocitation", "p3": "P3", "rp3beta": "RP3beta", "salsa": "Personalized SALSA",
             "ease": "EASE", "ials": "iALS", "gfcf": "GF-CF"}
    options = {"beta": "beta", "restart": "restart", "lam": "lambda", "half_life": "half life", "factors": "factors",
               "reg": "lambda", "alpha": "alpha", "vectors": "vectors", "weight": "weight"}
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


def verdict(d):
    """The slide cell of a paired difference: better or worse when its 95% interval excludes zero."""
    low, high = d["ci95"]
    kind = "better" if low > 0 else "worse" if high < 0 else "tie"
    return rf"\{kind}{{{signed(d['mean'])}}}"


@pytest.mark.parametrize("label", PAIRED)
def test_paired_table_row(label):
    assert has_row(REPORT, [label, *map(span, PAIRED[label])])


@pytest.mark.parametrize("suite, test", list(zip(SUITES, TESTS)), ids=SUITES)
def test_ltr_scores_match_the_app_path(suite, test):
    """The trained model's own test run and the app path through recommend() give the same scores."""
    assert test["summary"]["ltr"]["ndcg"] == LTR["test"][suite]["ndcg"]
    assert test["summary"]["ltr"]["hit"] == LTR["test"][suite]["hit"]
    assert test["paired"]["ltr_minus_fusion"] == LTR["test"][suite]["minus_fusion"]


# ---------- the random walk ----------

def walk(label):
    """The walk setting with this row label of the report table."""
    return next(s for s in WALKS["settings"] if walk_label(s) == label)


def best_of(method):
    return max((s for s in WALKS["settings"] if s["method"] == method), key=lambda s: s["selection"])


CHOSEN = walk(f"P3, half life {HALF_LIFE}")
TIMED = sorted((s for s in WALKS["settings"] if "half_life" in s["options"]), key=lambda s: s["options"]["half_life"])
UNTIMED = [s for s in WALKS["settings"][1:] if "half_life" not in s["options"]]


def walk_cells(setting):
    """A row of the walk table of the report: selection score, difference from the chosen walk, tests."""
    difference = r"\emph{chosen}" if setting is CHOSEN else span(setting["minus_chosen"])
    return [walk_label(setting), f3(setting["selection"]), difference, *(f3(setting[s]) for s in SUITES)]


def shown_walks():
    """The rows of the walk table: the best setting of each recommender by selection, and P3 with every half life."""
    best = {}
    for s in UNTIMED + WALKS["settings"][:1]:
        if s["method"] not in best or s["selection"] > best[s["method"]]["selection"]:
            best[s["method"]] = s
    return list(best.values()) + TIMED


@pytest.mark.parametrize("setting", shown_walks(), ids=walk_label)
def test_walk_table_row(setting):
    assert has_row(REPORT, walk_cells(setting))


def test_walk_table_shows_only_the_best_of_each_recommender():
    table = REPORT[REPORT.index("\\label{tab:walks}"):REPORT.index("\\end{tabular}", REPORT.index("\\label{tab:walks}"))]
    assert table.count("\\\\") - 1 == len(shown_walks())


def test_the_app_walk_is_the_setting_chosen_on_older_tasks():
    assert max(WALKS["settings"][1:], key=lambda s: s["selection"]) is CHOSEN
    assert (WALKS["chosen"]["method"], WALKS["chosen"]["options"]) == ("p3", {"half_life": HALF_LIFE})
    assert [CHOSEN[s] for s in SUITES] == TABLE["walk"]["ndcg"]
    assert [WALKS["settings"][0][s] for s in SUITES] == TABLE["cocitation"]["ndcg"]
    assert [WALKS["chosen_minus_cocitation"][s] for s in SUITES] == [t["paired"]["walk_minus_cocitation"] for t in TESTS]
    years = WALKS["tasks_by_year"]
    assert list(map(int, years)) == list(range(2010, 2019)) and sum(years.values()) == WALKS["selection_tasks"]
    assert f"and $h = {HALF_LIFE}$ years the half life" in REPORT
    assert (f"This gives {WALKS['selection_tasks']:,} tasks, from {min(years.values())} to {max(years.values())} per "
            "cut year") in REPORT
    grid = WALKS["grids"]

    def either(method, option):
        values = sorted({s["options"][option] for s in grid[method]})
        return ", ".join(f"{v:g}" for v in values[:-1]) + f" or {values[-1]:g}"
    for method in grid:  # every combination of the values was tried
        options = grid[method][0]["options"]
        assert len(grid[method]) == math.prod(len({s["options"][k] for s in grid[method]}) for k in options)
    assert (f"We tried {len(grid['ials'])} settings of iALS, with $f$ of {either('ials', 'factors')}, $\\lambda$ of "
            f"{either('ials', 'reg')} and $\\alpha$ of {either('ials', 'alpha')}, and {len(grid['gfcf'])} of GF-CF, with "
            f"$k$ of {either('gfcf', 'vectors')} and $w$ of {either('gfcf', 'weight')}, and list the best of each"
            ) in REPORT
    assert (f"Selection is the mean nDCG@10 over the {WALKS['selection_tasks']:,} tasks of the cut years 2010 to 2018, "
            f"and Difference the paired difference from the chosen walk on the same tasks") in REPORT
    assert (f"The table gives the best setting of each recommender by selection, with iALS and GF-CF chosen among "
            f"{len(grid['ials'])} and {len(grid['gfcf'])} settings") in REPORT
    assert "with its 95\\% interval from a bootstrap over citing papers and authors" in REPORT
    assert f"which come from {WALKS['selection_units']:,} citing papers and authors" in REPORT
    assert "resamples whole citing papers and authors, since one paper gives tasks in two cut years" in REPORT


def test_walk_claims():
    near = [s for s in WALKS["settings"] if s is not CHOSEN and within_noise(s["minus_chosen"])]
    assert all("half_life" in s["options"] for s in near)
    assert (f"P3 with a half life of {HALF_LIFE} years has the best selection score, {f3(CHOSEN['selection'])}, and "
            "is the walk of the app") in REPORT
    assert [s["options"]["half_life"] for s in near] == [1, 4]
    assert ("Only for the half lives of 1 and 4 years does the interval of the difference reach zero, at " +
            " and ".join(span(s["minus_chosen"]) for s in near)) in REPORT
    assert edges() == [("ials", "factors")]
    best = best_of("ials")["options"]
    flat = [s["selection"] for s in WALKS["grids"]["ials"]
            if (s["options"]["reg"], s["options"]["alpha"]) == (best["reg"], best["alpha"])]
    assert ("The best setting of every family lies inside the range we tried, except for the number of iALS factors, "
            f"where 32, 64 and 128 factors differ by at most {f3(max(flat) - min(flat))} in selection score") in REPORT
    assert all(s["minus_chosen"]["ci95"][1] < 0 for s in UNTIMED + WALKS["settings"][:1])
    gap = min(-s["minus_chosen"]["mean"] for s in UNTIMED)
    assert f"Every setting without the time weight is lower by at least {f3(gap)}, with an interval below zero" in REPORT
    assert f"and cocitation by {f3(-WALKS['settings'][0]['minus_chosen']['mean'])}" in REPORT
    p3, r1, r2 = walk("P3"), walk("RP3beta, beta 0.25"), walk("RP3beta, beta 0.5")
    assert p3["selection"] > r1["selection"] > r2["selection"]
    assert (f"Dividing by popularity lowers P3, from {f3(p3['selection'])} to {f3(r1['selection'])} with "
            f"$\\beta = 0.25$ and to {f3(r2['selection'])} with $\\beta = 0.5$") in REPORT
    test3 = [s["test3"] for s in TIMED]
    assert test3 == sorted(test3) and p3["test3"] > test3[-1], "on Test 3 a shorter half life scores lower"
    longest_first = TIMED[::-1]
    assert ("On Test 3, the shorter the half life, the lower the score: " +
            ", ".join(f3(s["test3"]) for s in longest_first[:-1]) + f" and {f3(longest_first[-1]['test3'])} for half "
            "lives of 8, 4, 2 and 1 years, against " + f"{f3(p3['test3'])} for plain P3") in REPORT
    close = [CHOSEN, *near]
    level = max(abs(a[t] - b[t]) for a in close for b in close for t in ("test1", "test2"))
    assert ("The selection tasks give too little evidence to separate half lives of 1, 2 and 4 years, and on Tests 1 and 2 these differ by "
            f"at most {f3(level)}") in REPORT


def edges():
    """For each family, the options of its best setting that sit at either end of the values we tried. RP3beta is left
    out: its edge is beta = 0, which is plain P3."""
    families = {}
    for s in WALKS["settings"] + [s for grid in WALKS["grids"].values() for s in grid]:
        if s["options"] and s["method"] != "rp3beta":
            families.setdefault((s["method"], "half_life" in s["options"]), []).append(s)
    out = []
    for settings in families.values():
        best = max(settings, key=lambda s: s["selection"])
        for key, value in best["options"].items():
            tried = sorted({s["options"][key] for s in settings})
            if value in (tried[0], tried[-1]):
                out.append((best["method"], key))
    return out


def short_name(setting):
    """How the text names a setting of the walk table."""
    o = setting["options"]
    if setting is CHOSEN:
        return "the chosen walk"
    years = f"{o.get('half_life')} year" + ("s" if o.get("half_life") != 1 else "")
    return {"cocitation": "cocitation", "p3": f"P3 with a half life of {years}" if o else "plain P3",
            "rp3beta": f"RP3beta with $\\beta = {o.get('beta')}$", "salsa": f"personalized SALSA with restart {o.get('restart')}",
            "ease": f"EASE with $\\lambda = {o.get('lam')}$", "ials": "the best iALS setting",
            "gfcf": "the best GF-CF setting"}[setting["method"]]


def best_single(suite):
    """The best single recommender on a test, picked after the fact among the main table and the walk table."""
    t = SUITES.index(suite)
    singles = [(TABLE[m]["ndcg"][t], TABLE[m]["label"].split(" (")[0].lower()) for m in ("popular", "content", "ppr")]
    singles += [(s[suite], short_name(s)) for s in WALKS["settings"]]
    return max(singles)


def test_learning_to_rank_against_the_best_single_recommender_of_each_test():
    ltr = TABLE["ltr"]["ndcg"]
    best = [best_single(s) for s in SUITES]
    assert ltr[0] > best[0][0] and ltr[1] > best[1][0] and ltr[2] < best[2][0]
    assert ("It is also ahead of the best single recommender of Tests 1 and 2, identified retrospectively from "
            f"Tables~\\ref{{tab:main}} and \\ref{{tab:walks}}, and behind {best[2][1]} on Test 3") in REPORT


SLIDE_WALKS = {"Cocitation": WALKS["settings"][0], "P3": walk("P3"), "Personalized SALSA": best_of("salsa"),
               "EASE, linear item model": best_of("ease"), "iALS, matrix factorization": best_of("ials"),
               "GF-CF, graph filter": best_of("gfcf"), "P3, half life 1": walk("P3, half life 1"),
               "P3, half life 4": walk("P3, half life 4")}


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
    paired = {cut: c["paired"] for cut, c in CUTS.items()}
    assert all(c["summary"]["ltr"]["ndcg"] > max(c["summary"]["walk"]["ndcg"], c["summary"]["fusion"]["ndcg"])
               for c in CUTS.values())
    assert all(p["ltr_minus_fusion"]["ci95"][0] > 0 for p in paired.values())
    assert [cut for cut, p in paired.items() if p["ltr_minus_walk"]["ci95"][0] > 0] == [2021]
    assert ("Its gain over rank fusion has an interval above zero at every cut, and its gain over the walk only at "
            "2021") in REPORT
    assert all(c["summary"]["walk"]["ndcg"] > c["summary"]["cocitation"]["ndcg"] for c in CUTS.values())
    assert [cut for cut, p in paired.items() if p["walk_minus_cocitation"]["ci95"][0] < 0] == [2021]
    assert "The walk stays above cocitation at every cut, with an interval that contains zero at 2021" in REPORT
    lead = negated(load("ltr_learners.json")["walk_alone"]["validation_minus_app"])
    tests = PAIRED["Learning to rank $-$ random walk"]
    assert lead["ci95"][0] > 0 and tests[1]["ci95"][0] > 0 and within_noise(tests[0]) and within_noise(tests[2])
    assert FRESH["paired"]["ltr_minus_walk"]["ci95"][0] > 0 and within_noise(FRESH["paired"]["walk_minus_cocitation"])
    assert ("Its gain over the walk has an interval above zero only on Test 2 among the three original tests, and also "
            "on the preregistered papers of 2026") in REPORT
    assert f"Later cuts leave fewer test papers, {CUTS[2021]['tasks']} and {CUTS[2022]['tasks']}" in REPORT


def test_papers_of_2026():
    s, p = FRESH["summary"], FRESH["paired"]
    assert (f"Test 1 on papers fetched after we published its protocol. {{\\color{{muted}}{FRESH['tasks']} papers}}"
            in SLIDES)
    assert min(p["ltr_minus_walk"]["ci95"][0], p["ltr_minus_fusion"]["ci95"][0]) > 0
    assert FRESH["cutoff_year"] == 2025 and FRESH["later_papers"]["file"] == "fresh_2026.jsonl"
    assert (f"Test 1 then ran unchanged on the {FRESH['tasks']} of these {FRESH['later_papers']['papers']:,} works "
            "that have at least six references in the corpus") in REPORT
    assert (f"Learning to rank reaches {f3(s['ltr']['ndcg'])}, cocitation {f3(s['cocitation']['ndcg'])}, rank fusion "
            f"{f3(s['fusion']['ndcg'])} and the walk {f3(s['walk']['ndcg'])}") in REPORT
    assert s["ltr"]["ndcg"] > max(v["ndcg"] for m, v in s.items() if m != "ltr")
    assert p["ltr_minus_fusion"]["ci95"][0] > 0
    assert (f"Learning to rank beats the walk by {span(p['ltr_minus_walk'])} and rank fusion by "
            f"{span(p['ltr_minus_fusion'])}") in REPORT
    assert (f"for {round(100 * s['ltr']['hit'])}\\% of the tasks, against {round(100 * s['walk']['hit'])}\\% for "
            "the walk") in REPORT
    assert f"For the walk against cocitation the interval contains zero, {span(p['walk_minus_cocitation'])}" in REPORT
    d = p["ltr_minus_walk"]
    assert (f"temporal evaluation on {FRESH['tasks']} papers published in 2026, whose protocol was published before "
            "the data were collected") in REPORT
    assert (f"improves nDCG@10 over the random walk by {f3(d['mean'])}, with a 95\\% bootstrap confidence interval "
            f"of [{bound(d['ci95'][0])}, {bound(d['ci95'][1])}]") in REPORT


LEARNER_LABELS = {"logistic": "Logistic regression (app)", "hgb": "Gradient boosting", "xgb": "XGBoost classifier",
                  "xgb_rank": "XGBoost, ranking objective", "logistic_no_ranks": "Logistic regression, without the ranks",
                  "logistic_embedding": "Logistic regression, with two embedding signals"}


@pytest.mark.parametrize("key", LEARNER_LABELS)
def test_learner_table_row(key):
    learner = LEARNERS[key]
    cells = [f3(learner["validation_ndcg"]), *(f3(learner["test"][s]["ndcg"]) for s in SUITES)]
    assert has_row(REPORT, [LEARNER_LABELS[key], *cells])


def test_app_learner_is_the_shipped_model():
    """The app takes the simplest learner, since no other is ahead of logistic regression beyond noise on validation."""
    app = LEARNERS[LTR["learner"]]
    assert LTR["learner"] == "logistic" and not any(LEARNERS[k]["validation_minus_app"]["ci95"][0] > 0 for k in LEARNERS)
    assert app["validation_ndcg"] == LTR["validation_ndcg"]
    assert all(app["test"][s]["ndcg"] == LTR["test"][s]["ndcg"] for s in SUITES)


def within_noise(d):
    """The 95% interval includes zero."""
    return d["ci95"][0] <= 0 <= d["ci95"][1]


def test_learner_claims():
    """No learner or set of signals is ahead of the app model on validation; without the ranks it is behind."""
    gap = {k: LEARNERS[k]["validation_minus_app"] for k in LEARNERS if k != "logistic"}
    assert {k for k, d in gap.items() if within_noise(d)} == {"hgb", "xgb", "xgb_rank", "logistic_embedding"}
    assert gap["logistic_no_ranks"]["ci95"][1] < 0
    assert (f"On validation, gradient boosting differs from logistic regression "
            f"by {span(gap['hgb'])}") in REPORT
    assert "both as a classifier and with its ranking objective, which targets nDCG directly, the interval also contains zero" in REPORT
    assert f"Without the percentile ranks the difference is {span(gap['logistic_no_ranks'])}" in REPORT
    assert f"With them the difference is {span(gap['logistic_embedding'])}, so we leave them out" in REPORT
    beyond = sorted((k, s) for k in gap for s in SUITES if not within_noise(LEARNERS[k]["test"][s]["minus_app"]))
    assert beyond == [("logistic_embedding", "test2"), ("logistic_no_ranks", "test2"), ("logistic_no_ranks", "test3")]
    emb2, raw2, raw3 = (LEARNERS[k]["test"][s]["minus_app"] for k, s in beyond)
    assert "On the tests, no other learner has an interval that excludes zero against logistic regression" in REPORT
    assert emb2["ci95"][0] > 0 and f"The embedding signals raise Test 2 by {span(emb2)}" in REPORT
    assert f"Without the ranks, the difference is {span(raw2)} on Test 2 and {span(raw3)} on Test 3" in REPORT


def test_the_weights_of_the_model_are_quoted():
    """The four largest weights of the logistic regression, as the report gives them."""
    top = sorted(LTR["weights"].items(), key=lambda kv: -abs(kv[1]))[:4]
    assert [k for k, _ in top] == ["rank:age", "rank:content", "citation_count", "rank:walk"]
    w = {k: ("+" if v >= 0 else "$-$") + f"{abs(v):.2f}" for k, v in top}
    assert (f"the largest absolute coefficients are those of the rank of the age, {w['rank:age']}, the rank of the content similarity, {w['rank:content']}, the citation count, "
            f"{w['citation_count']}, and the rank of the walk score, {w['rank:walk']}") in REPORT


def test_training_setup_is_described():
    per_cut = LTR["tasks_per_cutoff"]
    assert len(SIGNALS) == 9 and "nine signals" in REPORT and "Nine signals" in SLIDES
    assert f"$H_{{{POOL}}}$ holds the {POOL} papers with the highest hybrid score" in REPORT
    assert f"This produces {sum(per_cut.values()):,} tasks" in REPORT
    from scripts.train_ltr import learner
    logistic = learner("logistic")[-1]
    assert logistic.C == 1 and logistic.class_weight == "balanced"
    from sklearn.linear_model import LogisticRegression
    from scripts.train_ltr import APP_LEARNER, learner
    lr = learner(APP_LEARNER).steps[-1][1]
    assert isinstance(lr, LogisticRegression) and lr.C == 1 and lr.penalty in ("l2", "deprecated") and not lr.l1_ratio and lr.solver == "lbfgs"
    assert lr.class_weight == "balanced"
    assert ("The model is a logistic regression of scikit-learn \\citep{pedregosa2011} with L2 regularization, $C = 1$, "
            "the lbfgs solver and balanced class weights, applied after a standard scaler") in REPORT
    assert load("ltr_learners.json")["validation_training_cutoffs"] == list(range(2010, 2017))
    assert "we trained on the cut years 2010 to 2016 and scored on the 233 tasks of the cut year 2018" in REPORT
    assert f"Trained on {sum(per_cut.values()):,} tasks" in SLIDES
    walk = load("ltr_learners.json")["walk_alone"]
    assert (f"On the {per_cut[str(LTR['validation_cutoff'])]} validation tasks of the cut year 2018 it beats the walk "
            f"alone by {span(negated(walk['validation_minus_app'])).lstrip('+')}") in REPORT
    assert "Nine signals of a candidate" in SLIDES and "$9 \\times 2 =$ 18 inputs, one weight each" in SLIDES
    assert "Five signals" not in SLIDES and "Nine signals}\\\\per candidate" in SLIDES


# ---------- language models ----------

def ranker_rows():
    """Every row ranks the same first 100 candidates of rank fusion."""
    def row(label, per_suite, time):
        return [label, *(f3(per_suite[s]["ndcg"]) for s in SUITES), time]

    def seconds(result):
        return f"{result['seconds_per_request']['p50']:.2f} s"

    yield row("Rank fusion order", {s: LLM["baselines"][s]["fusion"] for s in SUITES},
              f"{LATENCY['fusion']['p50_ms']:.0f} ms")
    yield row("Learning to rank", {s: LLM["baselines"][s]["ltr_pool"] for s in SUITES},
              f"{LATENCY['ltr']['p50_ms']:.0f} ms")
    yield row("SLM, Qwen2.5 1.5B, one paper at a time", slm(SLM, "1.5b")["suites"], seconds(slm(SLM, "1.5b")))
    yield row("LLM, GLM 5.3 Flash, with citation evidence", LLM["suites"], seconds(LLM))


@pytest.mark.parametrize("cells", list(ranker_rows()), ids=lambda cells: cells[0])
def test_ranker_table_row(cells):
    """The report compares on the same 100 candidates; the slide gives learning to rank on the whole corpus, as on the
    results slide, so that it shows one score per test."""
    assert has_row(REPORT, cells)
    if cells[0] == "Learning to rank":
        whole = [f3(LLM["baselines"][s]["ltr"]["ndcg"]) for s in SUITES]
        assert whole == [f3(TABLE["ltr"]["ndcg"][t]) for t in range(3)]
        cells = [cells[0], *whole, cells[-1]]
    assert has_row(SLIDES, [SLIDE_RANKERS.get(cells[0], cells[0]), *cells[1:]])


def test_rankers_saw_the_same_candidates_and_none_won():
    def baselines(result):
        return {s: {k: v for k, v in result["baselines"][s].items() if k != "tasks"} for s in SUITES}

    assert baselines(LLM) == baselines(SLM)
    verdicts = [LLM["beats_ltr"], *(m["beats_ltr"] for m in SLM["models"].values())]
    assert not any(v for verdict in verdicts for v in verdict.values())
    assert LLM["seeds_shown"] == 30 and "titles of up to 30 saved papers" in REPORT


def test_language_model_claims():
    graph = [LLM["suites"][s]["minus_ltr_pool"] for s in SUITES]
    assert f"the differences are {span(graph[0])}, {span(graph[1])} and {span(graph[2])}" in REPORT
    seconds, ms = f"{LLM['seconds_per_request']['p50']:.0f}", f"{LATENCY['ltr']['p50_ms']:.0f}"
    assert f"It also takes a median of about {seconds} seconds per request, against {ms} milliseconds" in REPORT
    assert f"needs about two minutes per request against a median of {ms} milliseconds" in REPORT
    assert f"A large language model needs {seconds}~s per request and does not beat it." in SLIDES
    whole = [LLM["suites"][s]["minus_ltr"] for s in SUITES]
    assert has_row(SLIDES, ["Large model vs learning to rank", *map(verdict, whole), ""])
    assert not LLM["beats_ltr"]["ltr"]
    slower = LLM["seconds_per_request"]["p50"] * 1000 / LATENCY["ltr"]["p50_ms"]
    assert 4500 < slower < 5500 and "the large model is about 5,000 times slower" in SLIDES
    pool = [percent(LLM["baselines"][s]["pool_recall"]) for s in SUITES]
    assert f"The first 100 candidates of rank fusion hold {pool[0]}, {pool[1]} and {pool[2]} of the hidden papers" in REPORT
    over_fusion = [LLM["suites"][s]["minus_fusion"] for s in SUITES]
    assert over_fusion[0]["ci95"][0] > 0 and over_fusion[2]["ci95"][0] > 0 and within_noise(over_fusion[1])
    assert "above the order of rank fusion it was given on Tests 1 and 3, while on Test 2 the interval contains zero" in REPORT
    wins = [s for s, d in zip(SUITES, graph) if d["ci95"][0] > 0]
    losses = [s for s, d in zip(SUITES, graph) if d["ci95"][1] < 0]
    assert (wins, losses) == (["test3"], ["test2"])
    assert "it outperforms learning to rank on Test 3 and falls below it on Test 2, so it does not meet the predefined criterion" in REPORT
    assert "The large language model reranker outperforms learning to rank on Test 3 and falls below it on Test 2" in REPORT
    assert "It wins on Test 3 and loses on Test 2." in SLIDES
    assert round(LLM["seconds_per_request"]["p50"] / 60) == 2
    assert ("the larger one scores higher in one setting and lower in another, and needs about two minutes per "
            f"request instead of {ms} milliseconds") in REPORT
    pool_ltr, full_ltr = ([LLM["baselines"][s][k]["ndcg"] for s in SUITES] for k in ("ltr_pool", "ltr"))
    assert all(abs(p - f) < 0.005 for p, f in zip(pool_ltr[:2], full_ltr[:2])) and pool_ltr[2] > full_ltr[2]
    assert ("On them, learning to rank scores about as on the whole corpus in Tests 1 and 2 and higher in Test 3"
            in REPORT)
    small = slm(SLM, "1.5b")
    assert all(small["suites"][s]["minus_fusion"]["ci95"][1] < 0 for s in SUITES)
    assert ("The SLM falls below even the order of rank fusion it was given, with intervals below zero in all three "
            "tests") in REPORT
    empty = sum(r["named"] == 0 for r in LLM["rows"])
    assert f"In {empty} of the {len(LLM['rows'])} tasks the output used up the limit of 16,384 tokens" in REPORT


# ---------- claims in the text ----------

def result_claims():
    walk, fusion, ltr = (PAIRED[k] for k in ("Random walk $-$ cocitation", "Learning to rank $-$ rank fusion",
                                              "Learning to rank $-$ random walk"))
    assert walk[0]["ci95"][0] > 0 and walk[1]["ci95"][0] > 0 and walk[2]["ci95"][1] < 0
    yield ("A P3 random walk with a time weight scores higher than cocitation in the temporal and author history "
           "settings and lower in the random split")
    assert fusion[0]["ci95"][0] > 0 and fusion[1]["ci95"][0] > 0
    assert [d["ci95"][0] > 0 for d in ltr] == [False, True, False]
    yield ("scores higher than rank fusion in the temporal and author history settings, while its gain over the random "
           "walk has a 95\\% bootstrap confidence interval above zero only in the author history setting")
    yield "It beats personalized PageRank by " + three([d["mean"] for d in PAIRED["Cocitation $-$ PPR"]])
    yield "content similarity by " + three([d["mean"] for d in PAIRED["Cocitation $-$ content"]])
    walk = PAIRED["Random walk $-$ cocitation"]
    assert walk[0]["ci95"][0] > 0 and walk[1]["ci95"][0] > 0 and walk[2]["ci95"][1] < 0
    yield (f"The random walk beats cocitation on Tests 1 and 2, by {f3(walk[0]['mean'])} and {f3(walk[1]['mean'])}, "
           f"and loses to it on Test 3, by {f3(-walk[2]['mean'])}, all three with intervals that exclude zero")
    old, new = PERIODS["up_to_2020"], PERIODS["after_2020"]
    assert old["walk_minus_cocitation"]["ci95"][1] < 0 and within_noise(new["walk_minus_cocitation"])
    yield (f"The loss comes from the {old['tasks']} tasks of Test 3 whose paper is from 2020 or before, where the walk "
           f"scores {f3(old['ndcg']['walk'])} against {f3(old['ndcg']['cocitation'])} for cocitation, a difference of "
           f"{span(old['walk_minus_cocitation'])}. On the {new['tasks']} newer tasks the interval of the difference contains zero, at "
           f"{span(new['walk_minus_cocitation'])}")
    assert old["ltr_minus_cocitation"]["ci95"][1] < 0 and within_noise(new["ltr_minus_cocitation"])
    yield (f"Its difference from cocitation is {span(old['ltr_minus_cocitation'])} on the {old['tasks']} tasks up to "
           f"2020 and {span(new['ltr_minus_cocitation'])} on the {new['tasks']} newer ones")
    yield "by " + three([d["mean"] for d in PAIRED["Rank fusion $-$ hybrid"]])
    ltr_fusion, ltr_walk = PAIRED["Learning to rank $-$ rank fusion"], PAIRED["Learning to rank $-$ random walk"]
    assert ltr_fusion[0]["ci95"][0] > 0 and ltr_fusion[1]["ci95"][0] > 0 and within_noise(ltr_fusion[2])
    yield ("Learning to rank beats rank fusion on Tests 1 and 2, and on Test 3 the interval contains zero "
           "(Table~\\ref{tab:paired})")
    assert [within_noise(d) for d in ltr_walk] == [True, False, True] and ltr_walk[1]["ci95"][0] > 0
    assert all(d["mean"] > 0 for d in ltr_walk)
    yield ("Against the walk, the strongest individual method of the app on Tests 1 and 2, its mean is higher on all "
           "three tests, but only on Test 2 does the interval exclude zero")
    yield f"by the widest margin on Test 3 ({f3(TABLE['ppr']['ndcg'][2])} against {f3(TABLE['content']['ndcg'][2])})"
    yield (f"its Hit@10 on Test 2 is {f3(TABLE['popular']['hit'][1])}, above personalized PageRank at "
           f"{f3(TABLE['ppr']['hit'][1])} and content similarity at {f3(TABLE['content']['hit'][1])}")
    yield f"For {FUTURE['found_only_by_newer_papers']} of the {FUTURE['hidden_links_found']} hidden links"
    yield (f"moves cocitation from {f3(TABLE['cocitation']['ndcg'][2])} to "
           f"{f3(FUTURE['cocitation_ndcg_with_older_papers_only'])}")


def test_signal_order_claims():
    ndcg, hit = {m: TABLE[m]["ndcg"] for m in METHODS}, {m: TABLE[m]["hit"] for m in METHODS}
    classic = ("popular", "content", "ppr", "cocitation")
    assert all(max(classic, key=lambda m: ndcg[m][t]) == "cocitation" for t in range(3))
    assert all(ndcg["ppr"][t] > ndcg["content"][t] > ndcg["popular"][t] for t in range(3))
    assert all(min(METHODS, key=lambda m: ndcg[m][t]) == "popular" for t in range(3))
    assert hit["popular"][1] > hit["ppr"][1] > hit["content"][1]
    assert ndcg["walk"][0] > ndcg["fusion"][0] and ndcg["walk"][1] > ndcg["fusion"][1] and ndcg["walk"][2] < ndcg["fusion"][2]
    assert "It stays below the walk on Tests 1 and 2 and above it on Test 3" in REPORT
    singles = ("popular", "content", "ppr", "cocitation", "walk")
    assert [max(singles, key=lambda m: ndcg[m][t]) for t in range(3)] == ["walk", "walk", "cocitation"]
    assert "the strongest individual method of the app on Tests 1 and 2" in REPORT
    assert ndcg["hybrid"][0] < ndcg["ppr"][0] and ndcg["hybrid"][2] < ndcg["ppr"][2]
    assert f3(ndcg["hybrid"][1]) == f3(ndcg["ppr"][1])
    assert "falls below personalized PageRank alone on Tests 1 and 3 and only matches it on Test 2" in REPORT
    assert all(d["ci95"][0] < 0 < d["ci95"][1] for d in PAIRED["Rank fusion $-$ cocitation"])
    assert "Against cocitation, the interval of the difference contains zero in all three tests" in REPORT
    assert all(ndcg["ltr"][t] > ndcg["walk"][t] for t in range(3))
    assert [max(METHODS, key=lambda m: ndcg[m][t]) for t in range(3)] == ["ltr", "ltr", "cocitation"]


def search_and_speed_claims():
    retrieval = RESULTS["retrieval"]
    by = {s["method"]: s for s in retrieval["summary"]}
    assert within_noise(retrieval["paired_ndcg_at_10"]["merged_minus_embedding"])
    yield (f"On SciFact \\citep{{wadden2020,thakur2021}}, {retrieval['queries']} claims over {retrieval['documents']:,} "
           f"abstracts, the search box reaches nDCG@10 of {f3(by['bm25_embedding']['ndcg_at_10'])}")
    yield (f"against {f3(by['bm25']['ndcg_at_10'])} for BM25 alone and {f3(by['embedding']['ndcg_at_10'])} for the "
           "embeddings alone, and the interval of the difference between the embeddings and the merged search contains zero")
    mmr = {(r["method"], r["weight"]): r for r in RANDOM["diversity"]}
    assert f3(mmr["walk", 0]["ndcg"]) == f3(TABLE["walk"]["ndcg"][2]) and f3(mmr["ltr", 0]["ndcg"]) == f3(TABLE["ltr"]["ndcg"][2])
    yield (f"rises with $\\lambda = 0.15$ from {f3(mmr['walk', 0]['diversity'])} to {f3(mmr['walk', 0.15]['diversity'])} "
           f"for the walk and from {f3(mmr['ltr', 0]['diversity'])} to {f3(mmr['ltr', 0.15]['diversity'])} for learning to "
           f"rank, while nDCG@10 changes by {span(mmr['walk', 0.15]['minus_no_mmr'])} and "
           f"{span(mmr['ltr', 0.15]['minus_no_mmr'])}")
    lat = {x["method"]: x for x in RESULTS["latency"]["summary"]}
    m, r = lat["bm25_embedding"], LATENCY
    yield (f"Over {m['runs']} runs per search method and {r['ltr']['runs']} per recommender, the median and 95th percentile "
           f"are {m['p50_ms']:.1f} and {m['p95_ms']:.1f} ms for a search of the corpus with the merged search, which embeds "
           f"the query on the CPU, {r['ltr']['p50_ms']:.1f} and {r['ltr']['p95_ms']:.1f} ms for a recommendation with "
           f"learning to rank and {r['walk']['p50_ms']:.1f} and {r['walk']['p95_ms']:.1f} ms with the walk; a search of the "
           f"{CATALOG['papers']:,} papers of the catalog takes {CATALOG['latency']['p50_ms']:.1f} ms at the median")


def data_and_graph_claims():
    g = RESULTS["graph"]
    yield (f"The corpus has {g['papers']:,} papers, {RESULTS['graph']['sources']['OpenAlex']:,} from the topic "
           f"queries and {RESULTS['graph']['sources']['PeerRead']} from PeerRead. {g['abstracts']:,} of them, or "
           f"{round(100 * g['abstracts'] / g['papers'])}\\%, have an abstract")
    yield f"which gives a graph of {g['papers']:,} nodes and {g['edges']:,} directed edges"
    years = [int(p.get("year") or 0) for p in PAPERS]
    yield (f"Of the papers, {sum(y <= 2020 for y in years):,} were published up to 2020 and "
           f"{sum(2021 <= y <= 2025 for y in years):,} from 2021 to 2025")
    yield f"{g['isolates']} papers are isolated nodes, with no edge inside the corpus"
    gs = GRAPH_STRUCTURE
    assert gs["isolates"] == g["isolates"] and gs["largest_component"] == g["largest_component"]
    assert gs["communities"] == g["communities"]
    assert gs["papers_in_eight_largest"] == sum(sorted(g["community_sizes"].values(), reverse=True)[:8])
    yield f"{gs['dangling']} papers, the isolated ones included, cite no paper of the corpus"
    yield f"and {gs['outside_largest_not_isolated']} papers lie in smaller components"
    yield f"where the {gs['reciprocal_pairs']} pairs of papers that cite each other give one unweighted edge"
    yield (f"but {g['isolates']} of them are single isolated papers; the other {gs['papers_not_isolated']:,} papers "
           f"fall into {gs['communities_not_isolated']} communities, and the eight largest hold "
           f"{gs['papers_in_eight_largest']:,} of them")
    yield f"ignores edge direction, holds {g['largest_component']:,} papers"
    yield f"finds {g['communities']} communities with modularity {f3(g['modularity'])}"
    yield f"We then exclude the {DROPPED} records without authors"
    yield f"Repeated titles remain after grouping: {SHARED_RECORDS} records share {SHARED_TITLES} titles"
    yield "groups search results by title"
    yield f"inverted indices & {RESULTS['graph']['sources']['OpenAlex']:,} papers"
    st = VERSIONS["steps"]
    assert st["corpus"] == g["papers"] and st["without_authors"] == DROPPED and VERSIONS["edges"] == g["edges"]
    assert st["before_merge"] == st["unique_topic_records"] + st["peerread_records"] + st["peerread_openalex_works"]
    yield f"Results of the eight topic queries & {st['topic_results']:,}"
    yield f"Unique OpenAlex records of the queries & {st['unique_topic_records']:,}"
    yield f"matched to them & {st['peerread_records']} + {st['peerread_openalex_works']}"
    yield f"All records before grouping & {st['before_merge']:,}"
    yield f"& {st['records_in_groups']} in {st['groups']}"
    yield f"Records after grouping & {st['after_merge']:,}"
    yield f"excluding records without authors & {st['corpus']:,}"
    cut = TEMPORAL["historical_edges"]
    yield (f"Of the {g['edges']:,} edges, {VERSIONS['late_edges']} come only from a later version, and "
           f"{VERSIONS['late_edges_in_cut_graph']['2020']} of them lie in the graph cut at 2020, which has {cut:,} edges")
    yield f"For {VERSIONS['abstracts_from_later_version']} groups the abstract comes from a later version"
    d = VERSIONS_TEST1["without_late_versions_minus_snapshot"]
    assert max(abs(v["mean"]) for v in d.values()) < 0.005
    yield f"learning to rank by {f3(abs(d['ltr']['mean']))} [{bound(d['ltr']['ci95'][0])}, {bound(d['ltr']['ci95'][1])}]"
    yield f"and the walk by {span(d['walk'])}"
    sh = VERSIONS["targets_sharing_a_seed_title"]
    yield (f"{sh['temporal_recovery']['same_title']} of the {sh['temporal_recovery']['targets']} hidden papers of "
           f"Test 1, {sh['author_next']['same_title']} of the {sh['author_next']['targets']:,} of Test 2, "
           f"{sh['random_split']['same_title']} of the {sh['random_split']['targets']} of Test 3 and "
           f"{sh['temporal_recovery_fresh_2026']['same_title']} of the {sh['temporal_recovery_fresh_2026']['targets']}")
    sizes = sorted(g["community_sizes"].values(), reverse=True)
    yield f"The ninth largest has only {sizes[8]} papers."
    yield (f"Spearman correlation of {f3(g['pagerank_indegree_spearman'])} with the ranking by citations inside the "
           f"corpus and of {f3(g['pagerank_external_citations_spearman'])} with the citation counts")
    yield (f"{g['papers']:,} papers on artificial intelligence and machine learning, connected by {g['edges']:,} "
           "citation links between corpus papers")
    cf = CATALOG_FIELDS
    assert cf["records"] == CATALOG["papers"] and cf["fields"]["abstract"] == CATALOG["abstracts"]
    pct = lambda n: f"{round(100 * n / cf['records'])}\\%"  # noqa: E731
    yield (f"Of the {cf['records']:,} records, {cf['fields']['abstract']:,} ({pct(cf['fields']['abstract'])}) have an "
           f"abstract, {cf['fields']['authors']:,} ({pct(cf['fields']['authors'])}) have authors and "
           f"{cf['fields']['doi']:,} ({pct(cf['fields']['doi'])}) have a DOI")
    assert cf["openalex_id"] == cf["official_and_openalex"] + cf["openalex_only_aaai"] + cf["openalex_only_other"]
    yield (f"{cf['openalex_id']:,} carry an OpenAlex identifier: {cf['official_and_openalex']:,} that match an official "
           f"record, {cf['openalex_only_aaai']:,} of AAAI and {cf['openalex_only_other']} that appear only in OpenAlex")
    yield (f"The {cf['before_grouping']['Official']:,} official and {cf['before_grouping']['OpenAlex']:,} OpenAlex "
           f"records become {cf['records']:,} after grouping")
    yield f"none of the {ROBOTS['catalog']['urls']} URLs of the final crawl is disallowed"
    refs = sum(len(p["references"]) for p in PAPERS)
    yield f"{refs:,} references of which {RESULTS['graph']['edges']:,} point inside the corpus"
    yield f"a separate catalog of {CATALOG['papers']:,} conference papers for literature discovery"
    yield f"{CATALOG['papers']:,} in the catalog & Section"
    yield f"OpenAlex API for AAAI and missing fields & {CATALOG['papers']:,} papers"
    hosts = {}
    for url in {u for source in MANIFEST["sources"] for u in source.get("urls", [])}:
        host = url.split("/")[2]
        hosts[host] = hosts.get(host, 0) + 1
    pages = sum(n for h, n in hosts.items() if h not in ("api.openalex.org", "raw.githubusercontent.com"))
    yield (f"Crawl of {pages} HTML pages with the official paper lists of ICLR, NeurIPS, ICML and CVPR, "
           f"{hosts['raw.githubusercontent.com']} XML files of the ACL Anthology for ACL, EMNLP and NAACL, and "
           f"{hosts['api.openalex.org']} pages of the OpenAlex API")
    yield (f"The graph keeps only the {TEMPORAL['historical_papers']:,} papers published up to 2020, with "
           f"{TEMPORAL['historical_edges']:,} edges")
    yield f"Each of the {TEMPORAL['tasks']} papers"
    yield f"{TEMPORAL['hidden_edges']} in total"
    yield f"For {AUTHOR['authors']} authors"
    yield f"median size of {AUTHOR['median_library']:.0f}"
    yield f"{AUTHOR['targets']:,} in total"
    yield (f"We remove {RANDOM['hidden_links']} randomly chosen citation links, a third of the references of each of "
           f"{RANDOM['tasks']} papers drawn with seed 42")


def test_speed_was_measured_with_the_load_recorded():
    busy = max(*RESULTS["latency"]["load_average_1min"], *CATALOG["latency"]["load_average_1min"],
               load("latency_recommend.json")["load_average_1min"])
    cpus = RESULTS["environment"]["cpu_count"]
    assert f"on a laptop with {cpus} logical processors whose load average over one minute was at most {busy:.1f}" in REPORT


def test_arxiv_results_agree():
    check, missing = ARXIV["check_set"], ARXIV["without_abstract"]
    assert check["correct"] == check["matched"] and missing["abstracts_filled"] == ARXIV_TEST1["abstracts_filled"]


def arxiv_claims():
    check, missing = ARXIV["check_set"], ARXIV["without_abstract"]
    yield f"Atom XML & {ARXIV['matched']} papers"
    yield (f"To measure the matching, we also searched the {check['papers']} papers for which OpenAlex records an "
           "arXiv identifier")
    yield (f"The crawler matched {check['matched']} of them, all to the reference identifier, an observed precision "
           f"of {f3(check['precision'])} and recall of {f3(check['recall'])} on this set")
    assert ARXIV["searched"] == check["papers"] + missing["papers"]
    assert ARXIV["matched"] == check["matched"] + missing["matched"]
    g = RESULTS["graph"]
    before, after = g["abstracts"], g["abstracts"] + missing["abstracts_filled"]
    yield (f"Of the {missing['papers']} papers without an abstract, {missing['matched']} were matched and received an "
           f"abstract, which raises the share of papers with an abstract from {round(100 * before / g['papers'])}\\% "
           f"to {round(100 * after / g['papers'])}\\%")
    rest = missing["papers"] - missing["matched"]
    assert rest == missing["no_result"] + missing["other_titles"] + missing["same_title_other_authors"]
    yield (f"For the other {rest} the search returned no result for {missing['no_result']}, only other titles for "
           f"{missing['other_titles']} and the same title by other authors for {missing['same_title_other_authors']}")
    yield f"of which the arXiv crawler finds {missing['abstracts_filled']}"
    yield f"The OpenAlex snapshot has no abstract for {missing['papers']} of the {g['papers']:,} papers"
    t = ARXIV_TEST1
    yield (f"When we add the {t['abstracts_filled']} abstracts and rerun Test 1, {t['filled_in_cut_graph']} of them lie "
           f"in the graph cut at 2020 and touch {t['tasks_with_filled_paper']} of the {t['tasks']} tasks, "
           f"{t['filled_targets']} as hidden papers")
    d = t["arxiv_minus_snapshot"]
    yield f"Learning to rank changes by {span(d['ltr'])} and content similarity by {span(d['content'])}"
    assert all(d[m]["mean"] == 0 and d[m]["ci95"] == [0, 0] for m in ("popular", "ppr", "cocitation", "walk"))


@pytest.mark.parametrize("claim", [*result_claims(), *search_and_speed_claims(),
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

    assert [order("ndcg", t)[0] for t in range(3)] == ["ltr", "ltr", "cocitation"]
    assert "learning to rank on Tests 1 and 2 and cocitation on Test 3" in REPORT
    assert all(order(metric, t)[0] == order("ndcg", t)[0] for metric in ("precision", "map") for t in range(3))
    assert "Both put the same method first in each test as nDCG@10 does" in REPORT
    gaps = [TABLE[b][metric][t] - TABLE[a][metric][t] for metric in ("precision", "map") for t in range(3)
            for i, a in enumerate(order("ndcg", t)) for b in order("ndcg", t)[i + 1:]
            if TABLE[b][metric][t] > TABLE[a][metric][t]]
    assert max(gaps) < 0.007 and "differ by less than 0.007" in REPORT
    hidden = [len(t["targets"]) for t in TEMPORAL["observations"]]
    assert f"{sum(hidden) / len(hidden):.1f} on average in Test 1" in REPORT
    best = [sum(min(len(t.get("targets", t.get("relevant", []))), 10) / 10 for t in x["observations"])
            / len(x["observations"]) for x in TESTS]
    assert f"A perfect list would reach {f3(best[0])} on Test 1, {f3(best[1])} on Test 2 and {f3(best[2])} on Test 3" in REPORT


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
    assert (f"The five papers with the highest hub scores are surveys of knowledge graph research from {hub_years[0]} "
            f"to {hub_years[-1]}, and {WORDS[len(same)]} of the five with the highest authority scores are knowledge "
            f"graph embedding papers from {years[0]} and {years[-1]}") in REPORT
    top = GRAPH_STRUCTURE["communities_in_top"]
    assert len({p["community"] for p in g["top_papers"]}) == top["10"]["pagerank"]
    assert (f"The ten papers with the highest hub scores span {top['10']['hub']} Louvain communities, those with the "
            f"highest authority {top['10']['authority']} and those with the highest PageRank {top['10']['pagerank']}; "
            f"among the top 50 the counts are {top['50']['hub']}, {top['50']['authority']} and "
            f"{top['50']['pagerank']}") in REPORT


# ---------- slides ----------

def slide_claims():
    walk = PAIRED["Random walk $-$ cocitation"]
    assert [d["ci95"][0] > 0 for d in walk[:2]] == [True, True] and walk[2]["ci95"][1] < 0
    ltr_walk = PAIRED["Learning to rank $-$ random walk"]
    assert [within_noise(d) for d in ltr_walk] == [True, False, True] and ltr_walk[1]["ci95"][0] > 0
    assert FRESH["paired"]["ltr_minus_walk"]["ci95"][0] > 0
    yield (f"Learning to rank beats rank fusion on Tests 1 and 2 in {LATENCY['ltr']['p50_ms']:.0f}~ms, and the walk on "
           "Test 2 and on the papers of 2026")
    ndcg = {m: [*TABLE[m]["ndcg"], FRESH["summary"][m]["ndcg"]] for m in METHODS}
    best = [max(METHODS, key=lambda m: ndcg[m][t]) for t in range(4)]
    assert best == ["ltr", "ltr", "cocitation", "ltr"]
    yield "learning to rank is best on Tests 1, 2 and 2026; cocitation on Test 3."
    classic = ["popular", "content", "ppr", "cocitation", "walk"]
    top = sorted(classic, key=lambda m: -sum(ndcg[m]))[:2]
    assert sorted(top) == ["cocitation", "walk"]
    assert all(min(ndcg[m]) > max(ndcg["popular"] + ndcg["content"]) for m in top)
    best_single = [max(classic, key=lambda m: ndcg[m][t]) for t in range(3)]
    assert best_single == ["walk", "walk", "cocitation"]
    yield "the 3-step walk on Tests 1 and 2, cocitation on Test 3; both far above popularity and text."
    g, sources = RESULTS["graph"], g_sources()
    provenance = json.loads((ROOT / "data/provenance.json").read_text())
    assert len(provenance["topics"]) == 8 and provenance["selection"].startswith("First 400 ")
    yield "The 8 queries:} " + ", ".join(provenance["topics"]) + "."
    yield (f"8 topic queries $\\times$ 400 works, with their references $\\to$ {sources['OpenAlex']:,} papers")
    yield f"ICLR 2017 paper list, titles matched on OpenAlex $\\to$ {sources['PeerRead']:,} papers"
    yield f"{DROPPED} records without authors dropped"
    yield f"\\textbf{{Corpus}}\\\\{g['papers']:,} papers\\\\{g['edges']:,} citation links"
    yield f"\\textbf{{Catalog}}\\\\{CATALOG['papers']:,} papers"
    assert not ROBOTS["catalog"]["disallowed"]
    yield f"none of {ROBOTS['catalog']['urls']} pages disallowed"
    missing = ARXIV["without_abstract"]
    yield f"{missing['papers']} papers without abstract searched by title $\\to$ {missing['abstracts_filled']} abstracts"
    yield f"hide one third of the references of a paper written after 2020. {{\\color{{muted}}{TEMPORAL['tasks']} papers}}"
    yield f"find what they cite next. {{\\color{{muted}}{AUTHOR['authors']} authors}}"
    yield f"hide random citation links of a paper. {{\\color{{muted}}{RANDOM['hidden_links']} links}}"


def g_sources():
    return RESULTS["graph"]["sources"]


# The slides spell out what the report abbreviates.
SLIDE_LABELS = {"content": "Text similarity", "walk": "Random walk, 3 steps, time weighted",
                "hybrid": "Text + personalized PageRank"}
SLIDE_RANKERS = {"SLM, Qwen2.5 1.5B, one paper at a time": "Small language model (Qwen2.5 1.5B)",
                 "LLM, GLM 5.3 Flash, with citation evidence": "Large language model (GLM 5.3 Flash)"}


@pytest.mark.parametrize("method", METHODS)
def test_slide_results_table_row(method):
    """The slide table gives nDCG@10 on the three tests and the papers of 2026, the best of each column in bold."""
    columns = [[TABLE[m]["ndcg"][t] for m in METHODS] for t in range(3)]
    columns.append([FRESH["summary"][m]["ndcg"] for m in METHODS])
    i = list(METHODS).index(method)
    cells = [rf"\textbf{{{f3(c[i])}}}" if c[i] == max(c) else f3(c[i]) for c in columns]
    assert has_row(SLIDES, [SLIDE_LABELS.get(method, TABLE[method]["label"]), *cells])


@pytest.mark.parametrize("claim", list(slide_claims()))
def test_slides_quote_artifact(claim):
    assert claim in SLIDES, f"slides/main.tex should say {claim!r}"


def test_robots_audit_covers_the_current_crawl():
    manifest = json.loads((ROOT / "data/conferences/manifest.json").read_text())
    urls = {u for source in manifest["sources"] for u in source.get("urls", [])}
    assert ROBOTS["catalog"]["urls"] == len(urls) and ROBOTS["catalog"]["disallowed"] == []
    assert CATALOG["papers"] == manifest["papers"] and CATALOG["source_sha256"] == manifest["sha256"]
    assert not any("/static/" in u for u in urls)
    assert ROBOTS["api_endpoints"]["https://export.arxiv.org/api/query"] is False  # the report explains this case


def test_documents_link_the_code_and_the_results():
    metadata = (ROOT / "report/metadata.tex").read_text()
    assert r"\newcommand{\RepoURL}{https://github.com/hungtrab/ResearchLens}" in metadata
    assert re.search(r"\\newcommand\{\\ResultsURL\}\{https://github\.com/hungtrab/ResearchLens/blob/main/RESULTS\.md\}",
                     metadata)
    assert (ROOT / "RESULTS.md").exists()
    assert r"\url{\RepoURL}" in REPORT
    assert r"\href{\RepoURL}{github.com/hungtrab/ResearchLens}" in SLIDES and r"\href{\ResultsURL}{RESULTS.md}" in SLIDES


@pytest.mark.parametrize("method", ["cocitation", "walk", "ltr"])
def test_readme_table_row(method):
    row = f"| {TABLE[method]['label']} | " + " | ".join(f3(v) for v in TABLE[method]["ndcg"]) + " |"
    assert row in (ROOT / "README.md").read_text()


def test_results_page_is_up_to_date():
    assert (ROOT / "RESULTS.md").read_text() == render(), "run: uv run python -m scripts.results_md"


# ---------- writing rules ----------

@pytest.mark.parametrize("text", [REPORT, SLIDES], ids=["report", "slides"])
def test_documents_have_no_spliced_sentences(text):
    """A number glued to a word, as in 'setting.231', is left over from a bad edit."""
    assert not re.findall(r"[A-Za-z]\.\d", prose(text))
    sentences = [s.strip() for s in re.split(r"(?<=[a-z0-9])\. ", prose(text)) if len(s.split()) > 12]
    repeated = [s for s, n in Counter(sentences).items() if n > 1]
    assert not repeated, f"sentences written twice: {repeated[:3]}"


@pytest.mark.parametrize("path", ["report/main.tex", "slides/main.tex", "README.md", "RESULTS.md"])
def test_documents_use_no_long_dashes(path):
    text = (ROOT / path).read_text()
    assert "\u2014" not in text and "\u2013" not in text
    # A name and a student ID on the title slide are joined by an en dash, as on the HUST title pages.
    prose = [line for line in text.splitlines() if r"\draw" not in line and not line.lstrip().startswith("|")
             and not re.search(r"[a-z] -- \d{8}", line)]
    assert not any(" -- " in line or "---" in line for line in prose)


def prose(text):
    """The text a reader sees: no comments, file names or URLs."""
    text = re.sub(r"(?<!\\)%.*", "", text)
    files = r"\\(includegraphics|input|graphicspath|bibliography|bibliographystyle|usepackage|url)"
    return re.sub(files + r"(\[[^]]*\])?\{(?:[^{}]|\{[^{}]*\})*\}", "", text)


# Hyphenated names that the documents may use; every other hyphenated word is a compound to write without the hyphen.
NAMES = {"TF-IDF", "bge-small", "bge-small-en-v1.5", "scikit-learn", "SHA-256", "Zero-Shot", "User-Agent", "GF-CF",
         "Human-level", "Semi-Supervised", "z-ai", "glm-5.3-flash"}  # the last two are in paper titles


@pytest.mark.parametrize("text", [REPORT, SLIDES], ids=["report", "slides"])
def test_documents_write_compounds_without_hyphens(text):
    words = {w.rstrip(".") for w in re.findall(r"[A-Za-z][\w.]*(?:-[\w.]+)+", prose(text))} - NAMES
    assert not words, f"write these without a hyphen: {sorted(words)}"


@pytest.mark.parametrize("text", [REPORT, SLIDES], ids=["report", "slides"])
def test_documents_name_no_file_paths(text):
    found = re.findall(r"\b(?:artifacts|scripts|researchlens|tests|data)/\S*|\w+\.(?:py|json|jsonl|npz|pkl)\b", prose(text))
    assert not found, f"the documents should not name files: {found}"


def test_half_life_margin_in_methods():
    sel = {s["options"]["half_life"]: s["selection"] for s in TIMED}
    gap = max(sel[HALF_LIFE] - sel[1], sel[HALF_LIFE] - sel[4])
    assert 0 < gap and round(gap, 3) <= 0.003 and max(sel, key=sel.get) == HALF_LIFE
    assert f"$h = {HALF_LIFE}$ had the highest mean, within 0.003 of $h = 1$ and $h = 4$" in REPORT


def test_slide_explains_ndcg_with_two_hidden_papers():
    """The worked example of the evaluation slide: two hidden papers at ranks 1 and 4, at 9 and 10, or not found."""
    from researchlens.evaluation import ranking_metrics
    ranked = [f"p{i}" for i in range(1, 11)]
    scores = [ranking_metrics(ranked, hidden)["ndcg_at_10"] for hidden in (["p1", "p4"], ["p9", "p10"], ["x", "y"])]
    assert [f"{x:.2f}" for x in scores[:2]] == ["0.88", "0.36"] and scores[2] == 0
    for score, say in (("0.88", "found early"), ("0.36", "found late"), ("0", "not found")):
        assert f"{score}/{say}" in SLIDES


def test_slides_spell_out_abbreviations():
    for short in ("P3", "PPR", "SLM", "LLM", "TF-IDF"):
        assert not re.search(rf"\b{short}\b", SLIDES), f"the slides should spell out {short}"


def test_cold_start_slide():
    cold = json.loads((ROOT / "artifacts/cold_start_results.json").read_text())
    names = {"0": "none", "1–5": "1 to 5", ">5": "more than 5", "all": "all"}
    for key, name in names.items():
        row = cold["summary"][key]
        a, b = row["ltr"], row["ltr_coupling"]
        line = (f"{name} & {row['queries']} & {100 * a['candidate_recall']:.1f}\\% & "
                f"{100 * b['candidate_recall']:.1f}\\% & {a['ndcg']:.3f} & {b['ndcg']:.3f} \\\\")
        assert line in SLIDES, line
        lo, hi = row["ndcg_delta"]["ci95"]
        assert lo < 0 < hi
    assert f"{cold['testing']['papers']:,} papers, graph cut at {cold['testing']['cutoff']}" in SLIDES
    assert f"{cold['testing']['queries']} papers of {cold['testing']['last']}" in SLIDES


def test_hybrid_weights_claim():
    for test in TESTS:
        s = test["summary"]
        assert s["ppr"]["ndcg"] > s["content"]["ndcg"]
    assert "PPR alone scores higher than content similarity in every test" in REPORT


def test_candidate_recall_claim():
    cr = json.loads((ROOT / "artifacts/candidate_recall.json").read_text())
    t1, t2, t3 = (100 * cr[k]["recall"] for k in ("temporal_recovery", "author_next", "random_split"))
    assert cr["temporal_recovery"]["hidden"] == TEMPORAL["hidden_edges"]
    assert cr["random_split"]["hidden"] == RANDOM["hidden_links"]
    assert (f"it holds {t1:.1f}\\% of the hidden papers of Test 1, {t2:.1f}\\% of Test 2 and {t3:.1f}\\% of Test 3"
            in REPORT)


SCALE_NAMES = {"random": "Random", "popular": "Popularity (PageRank)", "content": "Content (TF-IDF)",
               "ppr": "Personalized PageRank", "cocitation": "Cocitation", "walk": "Random walk (P3, time weighted)",
               "fusion": "Rank fusion", "ltr": "Learning to rank"}


@pytest.mark.parametrize("method", list(SCALE_NAMES))
def test_corpus_size_ablation_row(method):
    small = load("slide_benchmark_recheck.json")["benchmarks"]
    large = load("slide_benchmark_expanded.json")["benchmarks"]
    cells = []
    for suite in ("test1", "test2", "test3", "fresh_2026"):
        for side in (small, large):
            value = side[suite]["summary"][method]["ndcg"]
            cells.append(f"{value:.4f}" if method == "random" else f3(value))
    assert SCALE_NAMES[method] + " & " + " & ".join(cells) + " \\\\" in REPORT


def test_corpus_size_ablation_claims():
    small = load("slide_benchmark_recheck.json")["benchmarks"]
    large = load("slide_benchmark_expanded.json")["benchmarks"]
    stats = load("benchmark_corpus_stats.json")
    assert f"{stats['expanded']['papers']:,} papers and {stats['expanded']['internal_edges']:,} internal" in REPORT
    assert f"{stats['expanded']['edges_per_paper']:.2f} internal links on average instead of " \
           f"{stats['original']['edges_per_paper']:.2f}" in REPORT
    assert f"only {stats['expanded']['papers_with_references']:,} papers have any references, and " \
           f"{stats['expanded']['isolates']:,} have no link" in REPORT
    for suite, key in (("test1", "ltr_minus_fusion"), ("test2", "ltr_minus_fusion"),
                       ("fresh_2026", "ltr_minus_fusion"), ("test2", "ltr_minus_walk"),
                       ("fresh_2026", "ltr_minus_walk")):
        assert span(large[suite]["paired"][key]) in REPORT, (suite, key)
    assert span(small["test3"]["paired"]["ltr_coupling_minus_ltr"]) in REPORT
    for suite in ("test1", "test2", "test3", "fresh_2026"):
        assert span(large[suite]["paired"]["ltr_coupling_minus_ltr"]) in REPORT, suite
    for method in ("cocitation", "fusion", "ltr"):
        for suite in small:
            change = large[suite]["summary"][method]["ndcg"] - small[suite]["summary"][method]["ndcg"]
            assert abs(change) <= 0.0145
    cold = load("cold_start_results.json")["summary"]
    assert f"For the {cold['0']['hidden_citations']} hidden papers with none, only " \
           f"{100 * cold['0']['ltr']['candidate_recall']:.0f}\\% are in the candidate set and nDCG@10 is " \
           f"{f3(cold['0']['ltr']['ndcg'])}" in REPORT
    assert f"more than five it is {f3(cold['>5']['ltr']['ndcg'])}" in REPORT
