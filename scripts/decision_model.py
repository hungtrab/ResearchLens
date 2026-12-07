"""Train the decision model: a gradient-boosted classifier that scores how likely a candidate is read next.

It learns from tasks we make ourselves on older snapshots of the citation graph, so it needs no human labels.
For each cut year 2010-2018 the graph keeps only papers up to that year; papers of the next two years give the
tasks (hide a third of a paper's references, or predict what an author cites for the first time). Cut year 2018
is the validation set; the model is then refit on 2010-2018 and tested once on the frozen tasks of Test 1 (E2),
Test 2 (E2b) and Test 3 (E3) against rank fusion. Edges hidden by Test 3 are removed from every training graph.

    uv run python scripts/decision_model.py                 # the default model of the app
    uv run python scripts/decision_model.py --query         # the model that also reads a topic sentence
    uv run --with xgboost python scripts/decision_model.py --compare-learners

Run embed_specter.py first."""
import argparse
import json
import pickle
import random
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from researchlens.decision import FEATURES, QUERY_FEATURES, candidate_signals, citation_links, with_ranks
from researchlens.evaluation import bootstrap_mean, ranking_metrics
from researchlens.mining import MiningEngine
from scripts.evaluate_author_next import authors, year

ROOT = Path(__file__).resolve().parents[1]
TRAIN_CUTOFFS = range(2010, 2019)
VALIDATION_CUTOFF = 2018
WINDOW = 2
MASKS = ("a", "b", "c")
PARAMS = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=100, l2_regularization=1.0)
SIGNALS = FEATURES[:-1]  # the ten signals; the fusion score is not an input
TOPIC_SIGNALS = SIGNALS + QUERY_FEATURES


class CutGraph:
    """The corpus cut at one year, with the citation links and SPECTER vectors the signals need."""

    def __init__(self, papers, cutoff, table):
        self.cutoff = cutoff
        self.engine = MiningEngine([p for p in papers if 0 < year(p) <= cutoff])
        self.refs, self.citers = citation_links(self.engine)
        self.vectors = np.stack([table[pid] for pid in self.engine.ids]).astype(np.float32)

    def candidates(self, seeds, query=None):
        return candidate_signals(self.engine, self.refs, self.citers, seeds, self.cutoff, self.vectors, query)


def text(paper):
    return paper["title"] + " " + (paper.get("abstract") or "")


def masked_tasks(papers, g, last, masks, with_query):
    """Test 1 style: hide a third of a later paper's references, with several masks per paper.
    The topic is the citing paper's own title and abstract, which its author has while writing."""
    for p in papers:
        if not g.cutoff < year(p) <= last:
            continue
        refs = sorted(set(g.engine.ids) & set(p.get("references", [])))
        if len(refs) >= 6:
            for mask in masks:
                hidden = set(random.Random(f"{mask}:{p['id']}").sample(refs, len(refs) // 3))
                yield sorted(set(refs) - hidden), hidden, text(p) if with_query else None


def author_tasks(papers, g, last, with_query):
    """Test 2 style: an author's papers and their references before the cut, and the papers the author cites
    for the first time after it. The topic is the titles of the author's new papers."""
    by_author = {}
    for p in papers:
        for name in authors(p):
            by_author.setdefault(name, []).append(p)
    ids = set(g.engine.ids)
    for _, written in sorted(by_author.items()):
        before = [p for p in written if 0 < year(p) <= g.cutoff]
        after = [p for p in written if g.cutoff < year(p) <= last]
        if not before or not after:
            continue
        library = ({p["id"] for p in before} | {r for p in before for r in p.get("references", [])}) & ids
        targets = ({r for p in after for r in p.get("references", [])} & ids) - library - {p["id"] for p in written}
        if len(library) >= 3 and targets:
            yield sorted(library), targets, " ".join(p["title"] for p in after) if with_query else None


def learner(name, signals):
    """A model that maps one row of signals and their ranks to a score; higher means read next."""
    if name == "logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))
    if name in ("hgb", "hgb_no_ranks"):
        return HistGradientBoostingClassifier(**PARAMS, random_state=42)
    from xgboost import XGBClassifier, XGBRanker
    xgb = dict(n_estimators=300, learning_rate=0.05, max_leaves=31, grow_policy="lossguide", tree_method="hist",
               min_child_weight=10, reg_lambda=1.0, random_state=42, n_jobs=8)
    return XGBRanker(objective="rank:ndcg", **xgb) if name == "xgb_rank" else XGBClassifier(**xgb)


def inputs(name, signals, x):
    x = x[:, [(FEATURES + QUERY_FEATURES).index(s) for s in signals]]
    return x if name == "hgb_no_ranks" else with_ranks(x)


def fit(name, signals, xs, ys):
    model = learner(name, signals)
    x, y = np.vstack([inputs(name, signals, x) for x in xs]), np.concatenate(ys)
    if name == "xgb_rank":  # one group per task
        return model.fit(x, y, qid=np.repeat(np.arange(len(xs)), [len(x) for x in xs]))
    return model.fit(x, y)


def scores(model, x):
    return model.predict_proba(x)[:, 1] if hasattr(model, "predict_proba") else model.predict(x)


def validation_ndcg(name, signals, model, xs, ys):
    out = []
    for x, y in zip(xs, ys):
        order = np.argsort(-scores(model, inputs(name, signals, x)), kind="stable")[:10]
        hits = set(np.flatnonzero(y))  # a task whose answers all miss the candidate pool scores 0
        out.append(ranking_metrics(list(order), hits)["ndcg_at_10"] if hits else 0.0)
    return float(np.mean(out))


def build_tables(papers, table, with_query):
    """Signals and labels of every training task, per cut year. Edges hidden by Test 3 never enter."""
    tables, counts = {}, {}
    start = time.time()
    for cutoff in TRAIN_CUTOFFS:
        g = CutGraph(papers, cutoff, table)
        last = min(cutoff + WINDOW, 2020)
        masks = MASKS if cutoff != VALIDATION_CUTOFF else MASKS[:1]
        tasks = list(masked_tasks(papers, g, last, masks, with_query))
        tasks += list(author_tasks(papers, g, last, with_query))
        xs, ys = [], []
        for seeds, targets, query in tasks:
            ids, x = g.candidates(seeds, query)
            xs.append(x)
            ys.append(np.array([pid in targets for pid in ids]))
        tables[cutoff], counts[cutoff] = (xs, ys), len(tasks)
        print(f"cut {cutoff}: {len(tasks)} tasks, {time.time() - start:.0f}s", flush=True)
    return tables, counts


def test_suites(papers, without_e3, table, split, with_query):
    """The frozen tasks of the three tests, each with the fusion nDCG@10 of the same task."""
    by_id = {p["id"]: p for p in papers}
    later = {}
    for p in papers:
        if year(p) > 2020:
            for name in authors(p):
                later.setdefault(name, []).append(p["title"])
    topic = (lambda q: q) if with_query else (lambda q: None)
    e2 = json.loads((ROOT / "artifacts/temporal_recovery.json").read_text())["observations"]
    e2b = json.loads((ROOT / "artifacts/author_next.json").read_text())["observations"]
    e3 = json.loads((ROOT / "artifacts/holdout_fusion.json").read_text())["observations"]
    fusion_e3 = {t["source"]: t["methods"]["fusion"]["ndcg"] for t in e3}
    graph_2020 = CutGraph(papers, 2020, table)
    graph_e3 = CutGraph(without_e3, max(year(p) for p in papers), table)
    return {
        "E2": (graph_2020, [(t["seeds"], t["targets"], t["methods"]["fusion"]["ndcg"], None,
                             topic(text(by_id[t["source"]]))) for t in e2]),
        "E2b": (graph_2020, [(t["seeds"], t["targets"], t["methods"]["fusion"]["ndcg"], None,
                              topic(" ".join(later[t["author"]]))) for t in e2b]),
        "E3": (graph_e3, [(t["seeds"], t["relevant"], fusion_e3[t["paper_id"]], t["paper_id"],
                           topic(text(by_id[t["paper_id"]]))) for t in split]),
    }


def frozen_candidates(suites):
    """Candidates and signals of every test task, computed once and shared by all learners."""
    return {suite: [(g.candidates(seeds, query), targets, fusion_ndcg, source, query)
                    for seeds, targets, fusion_ndcg, source, query in tasks]
            for suite, (g, tasks) in suites.items()}


def score(name, signals, model, tasks):
    """Mean nDCG@10, Recall@10, Hit@10 and Hit@5 on frozen tasks, and the paired difference from fusion."""
    rows = []
    for (ids, x), targets, fusion_ndcg, source, query in tasks:
        p = scores(model, inputs(name, signals, x))
        order = [ids[i] for i in np.argsort(-p, kind="stable") if ids[i] != source]
        top, targets = order[:10], set(targets)
        m = ranking_metrics(top, targets)
        bm25 = 0.0
        if query:  # the topic retriever alone: candidates ordered by BM25 against the topic
            column = (FEATURES + QUERY_FEATURES).index("query_bm25")
            alone = [ids[i] for i in np.argsort(-x[:, column], kind="stable") if ids[i] != source][:10]
            bm25 = ranking_metrics(alone, targets)["ndcg_at_10"]
        rows.append((m["ndcg_at_10"], m["recall_at_10"], float(bool(set(top) & targets)), fusion_ndcg, bm25,
                     float(bool(set(top[:5]) & targets))))
    a = np.array(rows)
    delta = list(a[:, 0] - a[:, 3])
    result = dict(tasks=len(rows), ndcg=float(a[:, 0].mean()), recall=float(a[:, 1].mean()), hit=float(a[:, 2].mean()),
                  hit5=float(a[:, 5].mean()), fusion_ndcg=float(a[:, 3].mean()),
                  minus_fusion=dict(mean=float(np.mean(delta)), ci95=bootstrap_mean(delta)), per_task=list(a[:, 0]))
    if any(t[4] for t in tasks):
        result["bm25_only_ndcg"] = float(a[:, 4].mean())
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--query", action="store_true", help="train the model that also reads a topic sentence")
    parser.add_argument("--compare-learners", action="store_true",
                        help="compare logistic regression, gradient boosting with and without ranks, and XGBoost")
    args = parser.parse_args()
    start = time.time()
    with (ROOT / "data/papers.jsonl").open() as source:
        papers = [json.loads(line) for line in source if line.strip()]
    saved = np.load(ROOT / "artifacts/specter.npz")
    table = dict(zip(saved["ids"].tolist(), saved["vectors"]))
    split = [json.loads(line) for line in (ROOT / "artifacts/recommendation_split.jsonl").open() if line.strip()]
    e3_hidden = {(t["paper_id"], r) for t in split for r in t["relevant"]}
    without_e3 = [dict(p, references=[r for r in p.get("references", []) if (p["id"], r) not in e3_hidden])
                  for p in papers]

    tables, counts = build_tables(without_e3, table, args.query)
    train = [tables[c] for c in TRAIN_CUTOFFS if c != VALIDATION_CUTOFF]
    train_x, train_y = sum((xs for xs, _ in train), []), sum((ys for _, ys in train), [])
    val_x, val_y = tables[VALIDATION_CUTOFF]
    frozen = frozen_candidates(test_suites(papers, without_e3, table, split, args.query))
    signals = TOPIC_SIGNALS if args.query else SIGNALS
    names = ("logistic", "hgb_no_ranks", "hgb", "xgb", "xgb_rank") if args.compare_learners else ("hgb",)

    results = {}
    for name in names:
        validation = validation_ndcg(name, signals, fit(name, signals, train_x, train_y), val_x, val_y)
        model = fit(name, signals, train_x + val_x, train_y + val_y)
        test = {suite: score(name, signals, model, tasks) for suite, tasks in frozen.items()}
        results[name] = dict(validation_ndcg=validation, test=test, model=model)
        print(name, f"validation {validation:.4f}",
              *(f"{s} {r['ndcg']:.3f} ({r['minus_fusion']['mean']:+.3f})" for s, r in test.items()), flush=True)

    def public(r):
        return dict(validation_ndcg=r["validation_ndcg"],
                    test={s: {k: v for k, v in t.items() if k != "per_task"} for s, t in r["test"].items()})

    if args.compare_learners:
        base = results["hgb"]["test"]
        out = dict(signals=signals, tasks_per_cutoff=counts, validation_cutoff=VALIDATION_CUTOFF,
                   learners={n: public(r) for n, r in results.items()})
        for n in names:  # paired difference from the gradient boosting model of the app
            for s, t in results[n]["test"].items():
                d = list(np.array(t["per_task"]) - np.array(base[s]["per_task"]))
                out["learners"][n]["test"][s]["minus_hgb"] = dict(mean=float(np.mean(d)), ci95=bootstrap_mean(d))
        (ROOT / "artifacts/decision_learners.json").write_text(json.dumps(out, indent=2))
    else:
        name = "decision_query_model" if args.query else "decision_model"
        r = results["hgb"]
        out = dict(features=signals, params=PARAMS, tasks_per_cutoff=counts, validation_cutoff=VALIDATION_CUTOFF,
                   **public(r))
        (ROOT / f"artifacts/{name}.json").write_text(json.dumps(out, indent=2))
        with (ROOT / f"artifacts/{name}.pkl").open("wb") as handle:
            pickle.dump(dict(variant="gbdt_rank_query" if args.query else "gbdt_rank", model=r["model"],
                             features=signals), handle)
    print(f"done in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
