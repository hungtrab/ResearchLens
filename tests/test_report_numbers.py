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
REPORT = (ROOT / "report/main.tex").read_text()
SLIDES = (ROOT / "slides/main.tex").read_text()
SUITES = ("test1", "test2", "test3")


def load(name):
    return json.loads((ROOT / "artifacts" / name).read_text())


TEMPORAL, AUTHOR, RANDOM = load("temporal_recovery.json"), load("author_next.json"), load("random_split.json")
TESTS = (TEMPORAL, AUTHOR, RANDOM)
CUTS = {2020: TEMPORAL, 2021: load("temporal_recovery_2021.json"), 2022: load("temporal_recovery_2022.json")}
FRESH = load("temporal_recovery_fresh_2026.json")  # Test 1 on papers of 2026, fixed before they were fetched
CITATIONS, COLLECTION = load("citation_sentiment.json"), load("citation_collection.json")  # citation sentences
LTR, LEARNERS, WALKS = load("ltr_model.json"), load("ltr_learners.json")["learners"], load("walk_selection.json")
LATENCY = load("latency_recommend.json")["summary"]
RESULTS, CATALOG, FUTURE = load("results.json"), load("catalog_results.json"), load("future_cociting.json")
ROBOTS = load("robots_audit.json")
ARXIV, ARXIV_TEST1 = load("arxiv_crawl.json"), load("temporal_recovery_arxiv.json")
LLM, SLM = load("llm_ranker_graph_pool100.json"), load("slm_ranker_pool100.json")
PERIODS = RANDOM["by_period"]
TABLE = {row["method"]: row for row in results_table(ROOT / "artifacts")}
MANIFEST = json.loads((ROOT / "data/conferences/manifest.json").read_text())
REVIEWED = {json.loads(line)["paper_id"] for line in (ROOT / "data/reviews.jsonl").open() if line.strip()}
CRAWL, SECTIONS = load("neurips_crawl.json"), load("review_sections.json")  # NeurIPS 2020 reviews and their test
CHECK = load("review_label_check.json")  # checks of the review sentence labels that came after their test
NEURIPS = set(CRAWL["papers_in_corpus"])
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


def review_links():
    """How many reviewed papers have an OpenAlex record, and how many have a citation link inside the corpus."""
    by = {p["id"]: p for p in PAPERS}
    found = sum(any(i.startswith("W") for i in [pid, *by[pid].get("alternate_ids", [])]) for pid in REVIEWED)
    edges = [(p["id"], r) for p in PAPERS for r in p.get("references", []) if r in by]
    return found, len(REVIEWED & {x for edge in edges for x in edge})


FOUND, LINKED = review_links()
MERGED = sum(a.startswith("W") for p in PAPERS for a in p.get("alternate_ids", []))


def shared_titles():
    """Titles that more than one record of the corpus carries, and how many records carry them."""
    from researchlens.catalog import title_key
    counts = Counter(title_key(p["title"]) for p in PAPERS)
    shared = [n for n in counts.values() if n > 1]
    return len(shared), sum(shared)


SHARED_TITLES, SHARED_RECORDS = shared_titles()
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
SLIDE_PAIRED = {"Random walk $-$ cocitation": "walk_minus_cocitation", "Rank fusion $-$ hybrid": "fusion_minus_hybrid",
                "Learning to rank $-$ random walk": "ltr_minus_walk", "Learning to rank $-$ rank fusion": "ltr_minus_fusion"}


@pytest.mark.parametrize("label", PAIRED)
def test_paired_table_row(label):
    assert has_row(REPORT, [label, *map(span, PAIRED[label])])


@pytest.mark.parametrize("label", SLIDE_PAIRED)
def test_slide_paired_table_marks_intervals_that_exclude_zero(label):
    values, intervals = [], []
    for d in (*PAIRED[label], FRESH["paired"][SLIDE_PAIRED[label]]):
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
    assert ("Only the half lives of 1 and 4 years are within noise of it, at " +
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
    assert ("The selection tasks cannot tell half lives of 1, 2 and 4 years apart, and on Tests 1 and 2 these differ by "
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
    assert ("It is also ahead of the best single recommender of Tests 1 and 2, picked after the fact from "
            f"Tables~\\ref{{tab:main}} and \\ref{{tab:walks}}, and behind {best[2][1]} on Test 3") in REPORT


SLIDE_WALKS = {"Cocitation": WALKS["settings"][0], "P3": walk("P3"), "Personalized SALSA": best_of("salsa"),
               "EASE, linear item model": best_of("ease"), "iALS, matrix factorization": best_of("ials"),
               "GF-CF, graph filter": best_of("gfcf"), "P3, half life 1": walk("P3, half life 1"),
               "P3, half life 4": walk("P3, half life 4")}


@pytest.mark.parametrize("label", SLIDE_WALKS)
def test_slide_walk_table_row(label):
    setting = SLIDE_WALKS[label]
    assert has_row(SLIDES, [label, f3(setting["selection"]), *(f3(setting[s]) for s in SUITES)])


def test_slide_walk_table_marks_the_chosen_walk():
    assert has_row(SLIDES, [rf"\textbf{{P3, half life {HALF_LIFE}}}", *(f3(CHOSEN[k]) for k in ("selection", *SUITES))])
    assert (f"Selection: mean over {WALKS['selection_tasks']:,} tasks from the cut years 2010 to 2018, best setting per "
            "family.") in SLIDES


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
    assert "The walk stays above cocitation at every cut, with a gain within noise at 2021" in REPORT
    assert "improves on cocitation on Tests 1 and 2 and at the cut year 2022, and is level with it at the cut year 2021" in REPORT
    lead = negated(load("ltr_learners.json")["walk_alone"]["validation_minus_app"])
    tests = PAIRED["Learning to rank $-$ random walk"]
    assert lead["ci95"][0] > 0 and tests[1]["ci95"][0] > 0 and within_noise(tests[0]) and within_noise(tests[2])
    assert FRESH["paired"]["ltr_minus_walk"]["ci95"][0] > 0 and within_noise(FRESH["paired"]["walk_minus_cocitation"])
    assert ("Its gain over the walk has an interval above zero on the validation year, on Test 2, at the cut year 2021 "
            "and on the papers of 2026, a test whose protocol we published before fetching its papers, and is within "
            "noise on Tests 1 and 3 and at the cut year 2022") in REPORT
    assert "and is level with it at the cut year 2021 and on the papers of 2026" in REPORT
    assert f"Later cuts leave fewer test papers, {CUTS[2021]['tasks']} and {CUTS[2022]['tasks']}" in REPORT


def test_papers_of_2026():
    s, p = FRESH["summary"], FRESH["paired"]
    assert f"Test 1 also ran once on {FRESH['tasks']} papers of 2026, fetched after we had published its protocol" in SLIDES
    assert f"Papers of 2026: Test 1 on {FRESH['tasks']} papers fetched after we had published its protocol" in SLIDES
    assert min(p["ltr_minus_walk"]["ci95"][0], p["ltr_minus_fusion"]["ci95"][0]) > 0
    assert "On the papers of 2026, learning to rank beats both the walk and rank fusion" in SLIDES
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
    assert f"The walk and cocitation are level, with a difference of {span(p['walk_minus_cocitation'])}" in REPORT
    assert (f"On {FRESH['tasks']} papers of 2026, fetched after we had published the protocol of this last test, it "
            f"beats the walk by {span(p['ltr_minus_walk'])}") in REPORT


LEARNER_LABELS = {"logistic": "Logistic regression (app)", "hgb": "Gradient boosting", "xgb": "XGBoost classifier",
                  "xgb_rank": "XGBoost, ranking objective", "logistic_no_ranks": "Logistic regression, without the ranks",
                  "logistic_embedding": "Logistic regression, with two embedding signals",
                  "logistic_sentiment": "Logistic regression, with two sentiment signals"}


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
    assert {k for k, d in gap.items() if within_noise(d)} == {"hgb", "xgb", "xgb_rank", "logistic_embedding",
                                                                "logistic_sentiment"}
    assert gap["logistic_no_ranks"]["ci95"][1] < 0
    assert (f"On validation, gradient boosting, the learner of our progress report, differs from logistic regression "
            f"by {span(gap['hgb'])}") in REPORT
    assert "is within noise both as a classifier and with its ranking objective" in REPORT
    assert f"Without the percentile ranks the difference is {span(gap['logistic_no_ranks'])}" in REPORT
    assert f"With them the difference is {span(gap['logistic_embedding'])}, so we leave them out" in REPORT
    assert (f"give a difference of {span(gap['logistic_sentiment'])}. We fixed this ablation before the sentences had "
            "labels, and it changes no test beyond noise either") in REPORT
    beyond = sorted((k, s) for k in gap for s in SUITES if not within_noise(LEARNERS[k]["test"][s]["minus_app"]))
    assert beyond == [("logistic_embedding", "test2"), ("logistic_no_ranks", "test2"), ("logistic_no_ranks", "test3")]
    emb2, raw2, raw3 = (LEARNERS[k]["test"][s]["minus_app"] for k, s in beyond)
    assert "On the tests, no other learner differs from logistic regression beyond noise" in REPORT
    assert emb2["ci95"][0] > 0 and f"The embedding signals raise Test 2 by {span(emb2)}" in REPORT
    assert f"Without the ranks, the difference is {span(raw2)} on Test 2 and {span(raw3)} on Test 3" in REPORT


def test_the_weights_of_the_model_are_quoted():
    """The four largest weights of the logistic regression, as the report gives them."""
    top = sorted(LTR["weights"].items(), key=lambda kv: -abs(kv[1]))[:4]
    assert [k for k, _ in top] == ["rank:age", "rank:content", "citation_count", "rank:walk"]
    w = {k: ("+" if v >= 0 else "$-$") + f"{abs(v):.2f}" for k, v in top}
    assert (f"the largest weights are those of the rank of the age, {w['rank:age']}, which puts the newest candidates "
            f"of a library first, the rank of the content similarity, {w['rank:content']}, the citation count, "
            f"{w['citation_count']}, and the rank of the walk score, {w['rank:walk']}") in REPORT


def test_training_setup_is_described():
    per_cut = LTR["tasks_per_cutoff"]
    assert len(SIGNALS) == 9 and "nine signals" in REPORT and "Nine signals" in SLIDES
    assert f"The candidates are the {POOL} best papers of the hybrid" in REPORT
    assert f"This gives {sum(per_cut.values()):,} tasks" in REPORT
    from scripts.train_ltr import learner
    logistic = learner("logistic")[-1]
    assert logistic.C == 1 and logistic.class_weight == "balanced"
    assert ("The model is a logistic regression of scikit-learn \\citep{pedregosa2011} with balanced class weights and "
            "$C = 1$, on the signals and their ranks scaled to zero mean and unit variance") in REPORT
    assert load("ltr_learners.json")["validation_training_cutoffs"] == list(range(2010, 2017))
    assert "we trained on the cut years 2010 to 2016 and scored on the 233 tasks of the cut year 2018" in REPORT
    assert f"Trained on {sum(per_cut.values()):,} tasks" in SLIDES
    walk = load("ltr_learners.json")["walk_alone"]
    assert (f"On the {per_cut[str(LTR['validation_cutoff'])]} validation tasks of the cut year 2018 it beats the walk "
            f"alone by {span(negated(walk['validation_minus_app'])).lstrip('+')}") in REPORT
    assert (f"Validation, trained up to 2016: {f3(LTR['validation_ndcg'])} on the "
            f"{per_cut[str(LTR['validation_cutoff'])]} tasks of 2018, against "
            f"{f3(walk['validation_ndcg'])} for the walk alone") in SLIDES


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
    assert has_row(REPORT, cells) and has_row(SLIDES, cells)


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
    assert f"takes about {seconds} seconds, against {ms} milliseconds" in REPORT
    assert f"needs {seconds} seconds per request instead of {ms} milliseconds" in REPORT
    assert f"The LLM wins only on Test 3, in {seconds}~s." in SLIDES
    differences = ", ".join(signed(d["mean"]) for d in graph[:2])
    assert f"Its differences from learning to rank are {differences} and {signed(graph[2]['mean'])}" in SLIDES
    pool = [percent(LLM["baselines"][s]["pool_recall"]) for s in SUITES]
    assert f"The first 100 candidates of rank fusion hold {pool[0]}, {pool[1]} and {pool[2]} of the hidden papers" in REPORT
    over_fusion = [LLM["suites"][s]["minus_fusion"] for s in SUITES]
    assert over_fusion[0]["ci95"][0] > 0 and over_fusion[2]["ci95"][0] > 0 and within_noise(over_fusion[1])
    assert "above the order of rank fusion it was given on Tests 1 and 3, while its gain on Test 2 is within noise" in REPORT
    wins = [s for s, d in zip(SUITES, graph) if d["ci95"][0] > 0]
    losses = [s for s, d in zip(SUITES, graph) if d["ci95"][1] < 0]
    assert (wins, losses) == (["test3"], ["test2"])
    assert "It wins on Test 3 and loses on Test 2, so by our rule it does not beat learning to rank" in REPORT
    assert "A large one given the citation evidence wins only on Test 3, loses on Test 2" in REPORT
    assert "It wins on Test 3 and loses on Test 2." in SLIDES
    assert "By a rule fixed before the runs, language models that rerank the same candidates do not beat it." in REPORT
    pool_ltr, full_ltr = ([LLM["baselines"][s][k]["ndcg"] for s in SUITES] for k in ("ltr_pool", "ltr"))
    assert all(abs(p - f) < 0.005 for p, f in zip(pool_ltr[:2], full_ltr[:2])) and pool_ltr[2] > full_ltr[2]
    assert ("On them, learning to rank scores about as on the whole corpus in Tests 1 and 2 and higher in Test 3"
            in REPORT)
    small = slm(SLM, "1.5b")
    assert all(small["suites"][s]["minus_fusion"]["ci95"][1] < 0 for s in SUITES)
    assert ("The SLM falls below even the order of rank fusion it was given, with intervals below zero in all three "
            "tests") in REPORT
    empty = sum(r["named"] == 0 for r in LLM["rows"])
    assert f"In {empty} of the {len(LLM['rows'])} tasks the reasoning used up the limit of 16,384 tokens" in REPORT


# ---------- claims in the text ----------

def result_claims():
    yield (f"A random walk that favors recent citing papers, chosen on {WALKS['selection_tasks']:,} tasks from nine "
           "older snapshots of the graph, beats cocitation on Tests 1 and 2 and loses on Test 3")
    yield (f"A learning to rank model trained on {sum(LTR['tasks_per_cutoff'].values()):,} tasks from the same snapshots "
           "beats rank fusion on Tests 1 and 2 and the walk on Test 2, and its other differences from the walk are "
           "within noise")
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
           f"{span(old['walk_minus_cocitation'])}. On the {new['tasks']} newer tasks the two are level, at "
           f"{span(new['walk_minus_cocitation'])}")
    assert old["ltr_minus_cocitation"]["ci95"][1] < 0 and within_noise(new["ltr_minus_cocitation"])
    yield (f"Its difference from cocitation is {span(old['ltr_minus_cocitation'])} on the {old['tasks']} tasks up to "
           f"2020 and {span(new['ltr_minus_cocitation'])} on the {new['tasks']} newer ones")
    yield "by " + three([d["mean"] for d in PAIRED["Rank fusion $-$ hybrid"]])
    ltr_fusion, ltr_walk = PAIRED["Learning to rank $-$ rank fusion"], PAIRED["Learning to rank $-$ random walk"]
    assert ltr_fusion[0]["ci95"][0] > 0 and ltr_fusion[1]["ci95"][0] > 0 and within_noise(ltr_fusion[2])
    yield ("Learning to rank beats rank fusion on Tests 1 and 2 and is within noise of it on Test 3 "
           "(Table~\\ref{tab:paired})")
    assert [within_noise(d) for d in ltr_walk] == [True, False, True] and ltr_walk[1]["ci95"][0] > 0
    assert all(d["mean"] > 0 for d in ltr_walk)
    yield ("Against the walk, the best single signal of the app on Tests 1 and 2, it gains on all three tests, and only "
           "the gain on Test 2 has an interval above zero")
    yield f"most clearly on Test 3 ({f3(TABLE['ppr']['ndcg'][2])} against {f3(TABLE['content']['ndcg'][2])})"
    yield (f"Its Hit@10 on Test 2 is {f3(TABLE['popular']['hit'][1])}, above personalized PageRank at "
           f"{f3(TABLE['ppr']['hit'][1])} and content similarity at {f3(TABLE['content']['hit'][1])}")
    yield f"For {FUTURE['found_only_by_newer_papers']} of the {FUTURE['hidden_links_found']} hidden links"
    yield (f"moves cocitation from {f3(TABLE['cocitation']['ndcg'][2])} to "
           f"{f3(FUTURE['cocitation_ndcg_with_older_papers_only'])}")
    yield f"in about {LATENCY['ltr']['p50_ms']:.0f} milliseconds per request"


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
    assert "the best single signal of the app on Tests 1 and 2" in REPORT
    assert ndcg["hybrid"][0] < ndcg["ppr"][0] and ndcg["hybrid"][2] < ndcg["ppr"][2]
    assert f3(ndcg["hybrid"][1]) == f3(ndcg["ppr"][1])
    assert "falls below personalized PageRank alone on Tests 1 and 3 and only matches it on Test 2" in REPORT
    assert all(d["ci95"][0] < 0 < d["ci95"][1] for d in PAIRED["Rank fusion $-$ cocitation"])
    assert "Against cocitation it is within noise in all three tests" in REPORT
    assert all(ndcg["ltr"][t] > ndcg["walk"][t] for t in range(3))
    assert [max(METHODS, key=lambda m: ndcg[m][t]) for t in range(3)] == ["ltr", "ltr", "cocitation"]


def opinion_claims():
    opinion = RESULTS["opinion"]
    by = {s["method"]: s for s in opinion["summary"]}
    lr, lexicon = by["tfidf_logreg"], by["aspect_lexicon"]
    (a, b), (c, d) = lr["macro_f1_ci95"], lexicon["macro_f1_ci95"]
    assert lr["macro_f1"] > lexicon["macro_f1"] and a < d and c < b  # the two intervals overlap
    yield (f"On the reviews, the classifier reaches {f3(lr['macro_f1'])} and the aspect rules {f3(lexicon['macro_f1'])} "
           "with our words, with overlapping intervals")
    dev = opinion["lexicon_dev_macro_f1"]
    assert dev["hu_liu"] < dev["ours"]
    yield f"at macro F1 {f3(dev['ours'])} against {f3(dev['hu_liu'])}"
    words = [sum(1 for w in (ROOT / "data/opinion_lexicon" / name).read_text(encoding="utf8").splitlines()
                 if w.strip() and not w.startswith(";")) for name in ("positive-words.txt", "negative-words.txt")]
    yield f"with {words[0]:,} positive and {words[1]:,} negative words of general English"
    yield f"development reviews was {f3(opinion['dev_macro_f1'])}"
    yield f"Peer reviews: the {RESULTS['opinion']['split_sizes']['test']} test reviews of PeerRead"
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
    assert len(REVIEWED) == reviewed
    yield f"and {reviewed - LINKED} of their {reviewed} papers have no citation links in the corpus"
    yield f"but only {len(REVIEWED | NEURIPS)} papers of the corpus have them, too few to train or test a ranking signal"
    yield f"which gives {LINKED} of them citation links"
    shown = ltr_suggestions()
    assert not NEURIPS & set(shown) and len(NEURIPS) == 9
    yield "Only nine corpus papers have NeurIPS reviews, and none of them is among the suggestions of the tests"
    with_reviews = sum(p in REVIEWED | NEURIPS for p in shown)
    yield (f"so {with_reviews} of the {len(shown):,} suggestions of learning to rank "
           f"{'has' if with_reviews == 1 else 'have'} reviews, {review_reach()}")


def citation_claims():
    """The citation sentences: how many Semantic Scholar gave, and how well the classifier labels them."""
    answers, withheld = COLLECTION["answers"], COLLECTION["withheld_by_doi_prefix"]
    yield f"Our client asks it about the {COLLECTION['citing_papers']:,} corpus papers that cite another corpus paper"
    yield f"Semantic Scholar gives the references of {answers['references']:,} of them"
    big = [withheld[p] for p in ("10.1145", "10.1007", "10.1016", "10.1109")]  # ACM, Springer, Elsevier, IEEE
    assert big == sorted(big, reverse=True) and min(big) > max(v for p, v in withheld.items() if p not in PUBLISHERS)
    yield (f"For {answers['withheld by the publisher']:,} more, the publisher keeps the references out of the API, "
           f"and {sum(big)} of these come from ACM, Springer, Elsevier and IEEE")
    other = answers["unknown or without references"] + answers["no identifier to look up"]
    assert COLLECTION["citing_papers"] == answers["references"] + answers["withheld by the publisher"] + other
    yield (f"The remaining {other} of the {COLLECTION['citing_papers']:,} are unknown to the API, come without "
           "references or have no identifier")
    from scripts.collect_citations import MIN_WORDS
    assert MIN_WORDS == 6
    yield f"drops {COLLECTION['fragments_dropped']} fragments of fewer than six words"
    corpus = CITATIONS["corpus"]
    assert (corpus["sentences"], corpus["links_with_sentences"]) == (COLLECTION["sentences"],
                                                                     COLLECTION["links_with_sentences"])
    links = RESULTS["graph"]["edges"]
    assert corpus["links"] == links
    yield f"We end with {corpus['sentences']:,} sentences on {corpus['links_with_sentences']:,} of the {links:,} links"
    yield f"& {corpus['sentences']:,} sentences\\\\"
    counts = CITATIONS["label_counts"]
    yield (f"{CITATIONS['sentences']:,} sentences of the ACL Anthology labeled by hand, {counts['positive']} positive, "
           f"{counts['negative']} negative and {counts['objective']:,} objective")
    yield f"The classifier learns from the {CITATIONS['sentences']:,} sentences of Athar's corpus"
    yield f"Athar's {CITATIONS['polar_phrases']} polar phrases"
    held = CITATIONS["held_out"]
    yield (f"Citation sentences: the {held['sentences']['test']:,} sentences about the {held['cited_papers']['test']} "
           "held out cited papers of Athar's corpus")
    lr, phrases, majority = (held["summary"][k] for k in ("tfidf_logreg", "polar_phrases", "majority"))
    gap = held["tfidf_logreg_minus_polar_phrases"]
    assert gap["ci95"][0] < 0 < gap["ci95"][1] and abs(gap["ci95"][0]) < 0.005
    yield (f"the classifier reaches macro F1 of {f3(lr['macro_f1'])}, against {f3(phrases['macro_f1'])} for Athar's "
           f"polar phrases, a gain of {span(gap)} whose interval just includes zero")
    yield f"always guessing objective is right for {100 * majority['accuracy']:.1f}\\% of these sentences"
    f1, tested = lr["f1"], held["test_label_counts"]
    assert min(f1, key=f1.get) == "negative"
    yield (f"The negative label is the hardest, with F1 of {f3(f1['negative'])} over {tested['negative']} sentences, "
           f"against {f3(f1['positive'])} for positive and {f3(f1['objective'])} for objective")
    labels = corpus["sentence_labels"]
    yield (f"the classifier labels {labels['positive']:,} of the {corpus['sentences']:,} sentences positive and "
           f"{labels['negative']} negative")
    yield (f"Of these {labels['positive'] + labels['negative']:,} positive or negative sentences, "
           f"{corpus['polar_sentences_citing_other_corpus_papers']} also cite another paper of our graph")
    assert corpus["suggestions"] == len(ltr_suggestions())
    yield (f"The {corpus['sentences']:,} sentences of our graph cover {corpus['links_with_sentences']:,} of the "
           f"{links:,} links, and {citation_reach()} of the "
           f"{corpus['suggestions']:,} suggestions of learning to rank in the three tests have at least one, against "
           f"{review_reach()} with reviews")
    yield (f"reaches macro F1 of {f3(lr['macro_f1'])} on held out cited papers, within noise of polar phrases, and "
           f"{citation_reach()} of the suggestions come with such sentences")


PUBLISHERS = {"10.1145": "ACM", "10.1007": "Springer", "10.1016": "Elsevier", "10.1109": "IEEE"}


def citation_reach():
    corpus = CITATIONS["corpus"]
    return f"{100 * corpus['suggestions_with_sentences'] / corpus['suggestions']:.1f}\\%"


@pytest.mark.parametrize("cells", [
    ["Citation sentences", "Most common label", "majority"], ["", "Athar's polar phrases", "polar_phrases"],
    ["", "TF-IDF + logistic regression", "tfidf_logreg"]])
def test_opinion_table_citation_row(cells):
    s = CITATIONS["held_out"]["summary"][cells[2]]
    low, high = s["macro_f1_ci95"]
    assert has_row(REPORT, [*cells[:2], f3(s["macro_f1"]), f"[{f3(low)}, {f3(high)}]", f3(s["accuracy"])])


@pytest.mark.parametrize("cells", [
    ["Peer reviews", "Most common label", "majority"], ["", "Aspect rules, our words", "aspect_lexicon"],
    ["", "Aspect rules, Hu and Liu lexicon", "aspect_lexicon_hu_liu"], ["", "TF-IDF + logistic regression", "tfidf_logreg"]])
def test_opinion_table_review_row(cells):
    s = {s["method"]: s for s in RESULTS["opinion"]["summary"]}[cells[2]]
    low, high = s["macro_f1_ci95"]
    assert has_row(REPORT, [*cells[:2], f3(s["macro_f1"]), f"[{f3(low)}, {f3(high)}]", f3(s["accuracy"])])


@pytest.mark.parametrize("cells", [
    ["Review sentences", "Most common label", "majority"], ["", "Athar's polar phrases", "polar_phrases"],
    ["", "Our review words", "review_words"], ["", "Hu and Liu lexicon", "hu_liu"],
    ["", "TF-IDF + logistic regression", "tfidf_logreg"]])
def test_opinion_table_review_sentence_row(cells):
    s = SECTIONS["polarity"]["summary"][cells[2]]
    low, high = s["macro_f1_ci95"]
    assert has_row(REPORT, [*cells[:2], f3(s["macro_f1"]), f"[{f3(low)}, {f3(high)}]", f3(s["accuracy"])])


def review_section_claims():
    """The crawl of the NeurIPS 2020 review pages and the test of the opinion rules on their sentences."""
    from scripts.crawl_neurips_reviews import DELAY
    assert DELAY == 1 and CRAWL["pages"] == CRAWL["papers_listed"] and not CRAWL["pages_missing"]
    assert len(CRAWL["sections"]) == 8 and set(CRAWL["sections"].values()) == {CRAWL["reviews"]}
    assert not ROBOTS["reviews"]["disallowed"] and ROBOTS["reviews"]["urls"] == CRAWL["pages"] + 1  # and the index
    reviews = f"{CRAWL['reviews']:,}"
    yield f"{reviews} reviews crawled from the NeurIPS 2020 proceedings"
    yield f"in eight sections and without scores & {reviews} reviews"
    yield f"missing abstracts from arXiv and {reviews} reviews of NeurIPS 2020"
    yield (f"one for each of their {CRAWL['papers_listed']:,} papers, through the HTTP client of the conference "
           "crawler at one page a second")
    yield f"The {reviews} reviews each have eight sections"
    yield "Nine of the papers are in our corpus by title"
    polarity, aspects = SECTIONS["polarity"], SECTIONS["aspects"]["aspects"]
    words = {k: polarity["summary"][k]["macro_f1"] for k in ("polar_phrases", "review_words", "hu_liu")}
    assert max(words, key=words.get) == "hu_liu" and polarity["classifier_wins"]
    assert all(d["ci95"][0] > 0 for d in polarity["tfidf_logreg_minus"].values())
    lr, best, test = f3(polarity["summary"]["tfidf_logreg"]["macro_f1"]), f3(words["hu_liu"]), polarity["sentences"]["test"]
    assert SECTIONS["papers"]["test"] == sum(SECTIONS["papers"].values()) // 5  # a random fifth of the papers
    yield (f"Review sentences: the {test:,} sentences of three sections in the {SECTIONS['papers']['test']} test "
           "papers of NeurIPS 2020")
    yield f"the classifier reaches macro F1 of {lr} and the word lists {f3(min(words.values()))} to {best}"
    yield f"Its gain over the best of them, the lexicon of Hu and Liu, is {span(polarity['tfidf_logreg_minus']['hu_liu'])}"
    yield (f"On sentences of the NeurIPS 2020 reviews, labeled by their section, the same kind of classifier reaches "
           f"{lr} against at most {best} for word lists")
    yield (f"and {lr} on sentences of NeurIPS 2020 reviews labeled by their sections, against at most {best} for word "
           "lists")
    yield f"Citation sentences reach {citation_reach()} of the suggestions, against {review_reach()} for reviews"
    assert SECTIONS["aspects"]["rules_beat_chance"] == ["soundness", "clarity", "novelty"]
    accuracy = {a: f"{f3(s['balanced_accuracy'])} [{f3(s['balanced_accuracy_ci95'][0])}, "
                   f"{f3(s['balanced_accuracy_ci95'][1])}]" for a, s in aspects.items()}
    yield (f"balanced accuracies of {accuracy['soundness']} for soundness, {accuracy['clarity']} for clarity and "
           f"{accuracy['novelty']} for novelty")

    def shares(key):
        p = [f"{100 * aspects[a][key]:.0f}\\%" for a in ("soundness", "clarity", "novelty")]
        return f"{p[0]}, {p[1]} and {p[2]}"
    yield (f"In these three sections, {shares('precision')} of the sentences a rule marks come from its own section, "
           f"but it finds only {shares('recall')} of the sentences there")


def review_label_check_claims():
    """The checks of the review sentence labels that came after their test."""
    aspects, overall, asks = CHECK["aspect_scores"], CHECK["overall_score"], CHECK["questions"]

    def interval(s, key):
        return f"{f3(s[key])} [{f3(s[key + '_ci95'][0])}, {f3(s[key + '_ci95'][1])}]"

    found = [aspects[a][source] for a in ("novelty", "soundness", "clarity") for source in ("classifier", "word_rules")]
    assert all(lo <= 0.5 <= hi for lo, hi in (f["balanced_accuracy_ci95"] for f in found))
    yield (f"Only reviews whose sum is not zero count, at most {max(f['low'] + f['high'] for f in found)} per aspect, "
           "and every balanced accuracy has an interval that includes chance, 0.5, for these labels and for the word "
           "rules alike")
    assert within_noise(overall["classifier_minus_word_rules"])
    yield (f"Over all {overall['reviews']:,} reviews with aspect sentences, the share of positive minus negative ones "
           f"follows the reviewer's overall score, with a Spearman correlation of {f3(overall['classifier']['spearman'])} "
           f"for the labels and {f3(overall['word_rules']['spearman'])} for the word rules, a difference of "
           f"{span(overall['classifier_minus_word_rules'])}. On ICLR 2017 reviews the labels are thus within noise of "
           "the word rules, so the transfer is not confirmed")
    share = {s: f"{100 * v:.1f}\\%" for s, v in asks["share_by_section"].items()}
    assert asks["test_sentences"] == SECTIONS["polarity"]["sentences"]["test"]
    yield (f"Under Weaknesses, {share['Weaknesses']} of the test sentences are questions, against {share['Strengths']} "
           "under Strengths")
    yield f"without the questions it still reaches {interval(asks, 'macro_f1_without_questions')}"


def ltr_suggestions():
    """The top ten of learning to rank on every task of the three tests."""
    return [pid for test in TESTS for o in test["observations"] for pid in o["methods"]["ltr"]["top10"]]


def review_reach():
    shown = ltr_suggestions()
    return f"{100 * sum(p in REVIEWED | NEURIPS for p in shown) / len(shown):.1f}\\%"


def search_and_speed_claims():
    retrieval = RESULTS["retrieval"]
    by = {s["method"]: s for s in retrieval["summary"]}
    assert within_noise(retrieval["paired_ndcg_at_10"]["merged_minus_embedding"])
    yield (f"On SciFact \\citep{{wadden2020,thakur2021}}, {retrieval['queries']} claims over {retrieval['documents']:,} "
           f"abstracts, the search box reaches nDCG@10 of {f3(by['bm25_embedding']['ndcg_at_10'])}")
    yield (f"against {f3(by['bm25']['ndcg_at_10'])} for BM25 alone and {f3(by['embedding']['ndcg_at_10'])} for the "
           "embeddings alone, a difference within noise")
    mmr = {(r["method"], r["weight"]): r for r in RANDOM["diversity"]}
    assert f3(mmr["walk", 0]["ndcg"]) == f3(TABLE["walk"]["ndcg"][2]) and f3(mmr["ltr", 0]["ndcg"]) == f3(TABLE["ltr"]["ndcg"][2])
    yield (f"rises with $\\lambda = 0.15$ from {f3(mmr['walk', 0]['diversity'])} to {f3(mmr['walk', 0.15]['diversity'])} "
           f"for the walk and from {f3(mmr['ltr', 0]['diversity'])} to {f3(mmr['ltr', 0.15]['diversity'])} for learning to "
           f"rank, while nDCG@10 changes by {span(mmr['walk', 0.15]['minus_no_mmr'])} and "
           f"{span(mmr['ltr', 0.15]['minus_no_mmr'])}")
    lat = {x["method"]: x for x in RESULTS["latency"]["summary"]}
    yield (f"At the median, a search of the corpus takes {lat['bm25_embedding']['p50_ms']:.1f} ms with the merged search, "
           f"which embeds the query on the CPU, a recommendation {LATENCY['ltr']['p50_ms']:.1f} ms with learning to rank "
           f"and {LATENCY['walk']['p50_ms']:.1f} ms with the walk, and a search of the {CATALOG['papers']:,} papers of the "
           f"catalog {CATALOG['latency']['p50_ms']:.1f} ms")


def data_and_graph_claims():
    g = RESULTS["graph"]
    yield f"The corpus has {g['papers']:,} papers, {g['abstracts']:,} of them with an abstract"
    years = [p.get("year") or 0 for p in PAPERS]
    assert sum(2015 <= y <= 2025 for y in years) > len(years) / 2
    yield "Most papers are from 2015 to 2025"
    yield f"gives {g['edges']:,} directed edges"
    yield f"{g['isolates']} papers have no edge inside the corpus"
    yield f"component holds {g['largest_component']:,} papers"
    yield f"finds {g['communities']} communities with modularity {f3(g['modularity'])}"
    yield f"among them {len(REVIEWED) - LINKED} of the {len(REVIEWED)} papers with peer reviews"
    yield f"It finds {FOUND} of the {len(REVIEWED)} papers, and their OpenAlex records bring the references"
    yield f"and {MERGED} OpenAlex records were merged this way"
    yield f"We drop the {DROPPED} records without authors"
    yield f"Some titles are still shared, {SHARED_TITLES} titles by {SHARED_RECORDS} records"
    yield "shows one search result per title"
    yield f"rebuilt from the API's word index & {RESULTS['graph']['sources']['OpenAlex']:,} papers"
    sources = RESULTS["graph"]["sources"]
    already = len(REVIEWED) - sources["PeerRead"]
    yield (f"{['No', 'One', 'Two', 'Three', 'Four'][already]} of the {len(REVIEWED)} were already in the corpus, so "
           f"PeerRead adds {sources['PeerRead']} papers")
    sizes = sorted(g["community_sizes"].values(), reverse=True)
    yield f"The ninth largest has only {sizes[8]} papers."
    yield f"(Spearman correlation {f3(g['pagerank_indegree_spearman'])})"
    yield f"({f3(g['pagerank_external_citations_spearman'])})"
    yield f"{g['papers']:,} papers on AI and machine learning with {g['edges']:,} citation links"
    yield f"The result is {CATALOG['papers']:,} papers, {CATALOG['abstracts']:,} of them with an abstract"
    yield f"A check of the {ROBOTS['catalog']['urls']} URLs of the final crawl against the robots.txt of their hosts finds none"
    yield f"a catalog of {CATALOG['papers']:,} papers of eight AI conferences from 2020 to 2026"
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
    yield f"changed the catalog from 129,596 papers to {CATALOG['papers']:,}"
    yield (f"The graph keeps only the {TEMPORAL['historical_papers']:,} papers published up to 2020, with "
           f"{TEMPORAL['historical_edges']:,} edges")
    yield f"Each of the {TEMPORAL['tasks']} papers"
    yield f"{TEMPORAL['hidden_edges']} in total"
    yield f"For {AUTHOR['authors']} authors"
    yield f"median size of {AUTHOR['median_library']:.0f}"
    yield f"{AUTHOR['targets']:,} in total"
    yield f"{RANDOM['tasks']} papers lose {RANDOM['hidden_links']} random citation links"
    yield f"{g['isolates']} isolated papers each form their own community"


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
    yield f"arXiv abstracts for {missing['abstracts_filled']} papers that had none"
    yield f"Atom XML & {ARXIV['matched']} papers"
    yield (f"On a check set of {check['papers']} papers whose arXiv identifier OpenAlex gives, the crawler matched "
           f"{check['matched']}, all to the right identifier, so precision is {f3(check['precision'])} and recall "
           f"{f3(check['recall'])}")
    yield (f"Among the {missing['papers']} papers without an abstract, it found {missing['matched']} on arXiv and "
           "filled their abstracts")
    yield f"of which the arXiv crawler finds {missing['abstracts_filled']}"
    yield f"OpenAlex gave no abstract for {missing['papers']} papers of the corpus"
    yield f"When we fill in the {ARXIV_TEST1['abstracts_filled']} abstracts and rerun Test 1"
    deltas = ARXIV_TEST1["arxiv_minus_snapshot"]
    assert all(within_noise(d) for d in deltas.values())
    yield (f"no method changes by more than {f3(max(abs(d['mean']) for d in deltas.values()))} in nDCG@10, and no "
           "change is beyond noise")


@pytest.mark.parametrize("claim", [*result_claims(), *opinion_claims(), *citation_claims(), *search_and_speed_claims(),
                                   *data_and_graph_claims(), *arxiv_claims(), *review_section_claims(),
                                   *review_label_check_claims()])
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
    ndcg = TABLE["ltr"]["ndcg"]
    assert all(ndcg[t] == max(TABLE[m]["ndcg"][t] for m in METHODS) for t in range(2))
    ltr_walk = PAIRED["Learning to rank $-$ random walk"]
    assert [within_noise(d) for d in ltr_walk] == [True, False, True] and ltr_walk[1]["ci95"][0] > 0
    yield "Learning to rank scores highest on Tests 1 and 2 and beats the walk beyond noise only on Test 2"
    walk = PAIRED["Random walk $-$ cocitation"]
    yield (f"the walk beats cocitation by {signed(walk[0]['mean'])} and {signed(walk[1]['mean'])}, and loses by "
           f"{f3(-walk[2]['mean'])} on Test 3")
    assert FRESH["paired"]["ltr_minus_walk"]["ci95"][0] > 0
    yield (f"Learning to rank beats rank fusion on Tests 1 and 2 in {LATENCY['ltr']['p50_ms']:.0f}~ms, and the walk on "
           "Test 2 and on the papers of 2026")
    by = {s["method"]: s for s in RESULTS["opinion"]["summary"]}
    rating = {r["method"]: r for r in RESULTS["opinion"]["rating"]["summary"]}
    held = CITATIONS["held_out"]["summary"]
    gap = CITATIONS["held_out"]["tfidf_logreg_minus_polar_phrases"]
    assert gap["ci95"][0] < 0
    yield f"\\bigmetric{{{f3(held['tfidf_logreg']['macro_f1'])}}}{{macro F1 on held out citation sentences}}"
    yield f"Athar's {CITATIONS['sentences']:,} sentences labeled by hand."
    yield f"Polar phrases {f3(held['polar_phrases']['macro_f1'])}, within noise."
    yield f"Such sentences reach {citation_reach()} of suggestions, reviews {review_reach()}."
    polarity = SECTIONS["polarity"]["summary"]
    lr, best = f3(polarity["tfidf_logreg"]["macro_f1"]), f3(polarity["hu_liu"]["macro_f1"])
    yield f"\\bigmetric{{{lr}}}{{macro F1 on review sentences}}"
    yield (f"{SECTIONS['papers']['test']} held out NeurIPS 2020 papers, each sentence labeled by its section. Word "
           f"lists {best} at most.")
    sentiment = LEARNERS["logistic_sentiment"]
    assert within_noise(sentiment["validation_minus_app"]) and all(
        within_noise(sentiment["test"][s]["minus_app"]) for s in SUITES)
    yield (f"Macro F1 {f3(held['tfidf_logreg']['macro_f1'])} on citation sentences, within noise of polar phrases, and "
           f"{lr} on review sentences, above every word list. Citation sentences reach {citation_reach()} of "
           "suggestions. No gain as a ranking signal.")
    yield (f"PeerRead: macro F1 {f3(by['tfidf_logreg']['macro_f1'])} on score labels, RMSE "
           f"{f3(rating['tfidf_ridge']['rmse'])}.")
    yield f"\\bigmetric{{{CRAWL['reviews']:,}}}{{peer reviews}}"
    yield f"without the {DROPPED} records that have no authors"
    yield f"PeerRead adds {sum(RESULTS['opinion']['split_sizes'].values()):,} scored ICLR 2017 reviews."
    yield f"\\bigmetric{{{g_sources()['OpenAlex']:,}}}{{papers}}"
    g = RESULTS["graph"]
    yield f"{g['communities']} communities, modularity {f3(g['modularity'])}"
    yield f"(Spearman {f3(g['pagerank_indegree_spearman'])})"
    yield f"The corpus: {g['papers']:,} papers and {g['edges']:,} citation links, without the {DROPPED} records"
    yield f"\\bigmetric{{{CATALOG['papers']:,}}}"
    assert not ROBOTS["catalog"]["disallowed"] and not ROBOTS["reviews"]["disallowed"]
    yield (f"No robots.txt rule blocks any of the {ROBOTS['catalog']['urls']} catalog pages or the "
           f"{CRAWL['pages']:,} review pages.")
    missing = ARXIV["without_abstract"]
    yield f"\\bigmetric{{{missing['abstracts_filled']}}}{{abstracts}}"
    yield f"Title search for the {missing['papers']} papers without an abstract."
    yield f"\\bigmetric{{{TEMPORAL['tasks']}}}"
    yield f"\\bigmetric{{{AUTHOR['authors']}}}"
    yield f"\\bigmetric{{{RANDOM['hidden_links']}}}"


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


@pytest.mark.parametrize("claim", list(slide_claims()))
def test_slides_quote_artifact(claim):
    assert claim in SLIDES, f"slides/main.tex should say {claim!r}"


def test_robots_audit_covers_the_current_crawl():
    manifest = json.loads((ROOT / "data/conferences/manifest.json").read_text())
    urls = {u for source in manifest["sources"] for u in source.get("urls", [])}
    assert ROBOTS["catalog"]["urls"] == len(urls) and ROBOTS["catalog"]["disallowed"] == []
    assert ROBOTS["reviews"]["hosts"] == {"proceedings.neurips.cc": ROBOTS["reviews"]["urls"]}
    assert ROBOTS["reviews"]["disallowed"] == []
    assert CATALOG["papers"] == manifest["papers"] and CATALOG["source_sha256"] == manifest["sha256"]
    assert not any("/static/" in u for u in urls)
    assert ROBOTS["api_endpoints"]["https://export.arxiv.org/api/query"] is False  # the report explains this case


def test_documents_link_the_code_and_the_results():
    metadata = (ROOT / "report/metadata.tex").read_text()
    assert r"\newcommand{\RepoURL}{https://github.com/hungtrab/ResearchLens}" in metadata
    assert re.search(r"\\newcommand\{\\ResultsURL\}\{https://github\.com/hungtrab/ResearchLens/blob/main/RESULTS\.md\}",
                     metadata)
    assert (ROOT / "RESULTS.md").exists()
    assert r"\url{\RepoURL}" in REPORT and r"\url{\ResultsURL}" in REPORT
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
    prose = [line for line in text.splitlines() if r"\draw" not in line and not line.lstrip().startswith("|")]
    assert not any(" -- " in line or "---" in line for line in prose)


def prose(text):
    """The text a reader sees: no comments, file names or URLs."""
    text = re.sub(r"(?<!\\)%.*", "", text)
    files = r"\\(includegraphics|input|graphicspath|bibliography|bibliographystyle|usepackage|url)"
    return re.sub(files + r"(\[[^]]*\])?\{(?:[^{}]|\{[^{}]*\})*\}", "", text)


# Hyphenated names that the documents may use; every other hyphenated word is a compound to write without the hyphen.
NAMES = {"TF-IDF", "bge-small", "bge-small-en-v1.5", "scikit-learn", "SHA-256", "Zero-Shot", "User-Agent", "GF-CF",
         "Human-level", "Semi-Supervised"}  # the last two are in paper titles


@pytest.mark.parametrize("text", [REPORT, SLIDES], ids=["report", "slides"])
def test_documents_write_compounds_without_hyphens(text):
    words = {w.rstrip(".") for w in re.findall(r"[A-Za-z][\w.]*(?:-[\w.]+)+", prose(text))} - NAMES
    assert not words, f"write these without a hyphen: {sorted(words)}"


@pytest.mark.parametrize("text", [REPORT, SLIDES], ids=["report", "slides"])
def test_documents_name_no_file_paths(text):
    found = re.findall(r"\b(?:artifacts|scripts|researchlens|tests|data)/\S*|\w+\.(?:py|json|jsonl|npz|pkl)\b", prose(text))
    assert not found, f"the documents should not name files: {found}"


def test_readme_quotes_the_citation_results():
    held = CITATIONS["held_out"]["summary"]
    plain = (citation_reach().replace("\\%", "%"), review_reach().replace("\\%", "%"))
    assert (f"reaches macro F1 {f3(held['tfidf_logreg']['macro_f1'])} on held out cited papers, within noise of his "
            f"polar phrases at {f3(held['polar_phrases']['macro_f1'])}, and {plain[0]} of the suggestions in the tests "
            f"have citation sentences, against {plain[1]} with peer reviews") in (ROOT / "README.md").read_text()
