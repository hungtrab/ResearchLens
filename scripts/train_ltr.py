"""Train the learning to rank model: a logistic regression that scores how likely a candidate is read next.

It learns from tasks we build ourselves on older snapshots of the citation graph, so it needs no manual labels.
For each cut year 2010-2018 the graph keeps only the papers up to that year, and the papers of the next two years
give the tasks: hide a third of a paper's references, or predict what an author cites for the first time. Cut year
2018 is the validation set. Its tasks cite from 2019 and 2020, so the models scored on it learn only from the cut years
2010-2016, whose tasks end in 2018, and no citing paper is on both sides. Gradient boosting, the learner of our
progress report, and XGBoost score no better there than logistic regression, so the app takes the simplest learner.
It is then refit on 2010-2018 and scored on the frozen tasks of Tests 1 to 3. Links hidden by Test 3 are removed from
every training graph.

One more ablation, fixed before the citation sentences had any label, adds two signals from them: the log of the
number of positive and of negative sentences in which papers of the graph cite a candidate. Only links of the graph
of a task count, so a hidden link gives no sentence. The app model stays as it is: the ablation only tells whether
the opinions of citing papers would raise nDCG@10 on validation.

    uv run python -m scripts.train_ltr                     # the model of the app
    uv run --with xgboost-cpu python -m scripts.train_ltr --compare-learners   # other learners and three ablations

Run scripts/embed_corpus.py first, for the embedding signals, and make citations, for the sentiment signals."""
import argparse
import json
import pickle
import random
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from researchlens.evaluation import bootstrap_mean, cut_engine, engine_with_vectors, ranking_metrics, year
from researchlens.ltr import SIGNALS, candidates, citation_links, with_ranks
from scripts.evaluate_author_next import authors

ROOT = Path(__file__).resolve().parents[1]
TRAIN_CUTOFFS = range(2010, 2019)
VALIDATION_CUTOFF = 2018
WINDOW = 2
MASKS = ("a", "b", "c")
HGB = dict(max_iter=300, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=100, l2_regularization=1.0)
APP_LEARNER = "logistic"  # the simplest learner within noise of the best on validation, see artifacts/ltr_learners.json
LEARNERS = ("logistic", "hgb", "xgb", "xgb_rank", "logistic_no_ranks", "logistic_embedding", "logistic_sentiment")
EXTRA = {"logistic_embedding": [len(SIGNALS), len(SIGNALS) + 1],  # the columns that an ablation adds to the signals
         "logistic_sentiment": [len(SIGNALS) + 2, len(SIGNALS) + 3]}
SENTENCES = ROOT / "data/citation_contexts.jsonl"  # labeled citation sentences, from make citations


def masked_tasks(papers, engine, cutoff, last, masks):
    """Test 1 style: hide a third of a later paper's references, with one random mask per name in masks. Yields the
    paper, the library and the hidden papers."""
    for p in papers:
        if not cutoff < year(p) <= last:
            continue
        refs = sorted(set(engine.ids) & set(p.get("references", [])))
        if len(refs) >= 6:
            for mask in masks:
                hidden = set(random.Random(f"{mask}:{p['id']}").sample(refs, len(refs) // 3))
                yield p["id"], sorted(set(refs) - hidden), hidden


def author_tasks(papers, engine, cutoff, last):
    """Test 2 style: an author's papers and their references before the cut, and the papers the author cites for
    the first time after it. Yields the author, the library and the targets."""
    by_author = {}
    for p in papers:
        for name in authors(p):
            by_author.setdefault(name, []).append(p)
    ids = set(engine.ids)
    for name, written in sorted(by_author.items()):
        before = [p for p in written if 0 < year(p) <= cutoff]
        after = [p for p in written if cutoff < year(p) <= last]
        if not before or not after:
            continue
        library = ({p["id"] for p in before} | {r for p in before for r in p.get("references", [])}) & ids
        targets = ({r for p in after for r in p.get("references", [])} & ids) - library - {p["id"] for p in written}
        if len(library) >= 3 and targets:
            yield name, sorted(library), targets


def learner(name):
    """A model that maps one row of signals and their ranks to a score; higher means read next."""
    if name.startswith("logistic"):
        # Inputs scaled to unit variance, so that the weights compare; balanced classes, since few candidates are hits.
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))
    if name == "hgb":
        return HistGradientBoostingClassifier(**HGB, random_state=42)
    from xgboost import XGBClassifier, XGBRanker
    xgb = dict(n_estimators=300, learning_rate=0.05, max_leaves=31, grow_policy="lossguide", tree_method="hist",
               min_child_weight=10, reg_lambda=1.0, random_state=42, n_jobs=8)
    return XGBRanker(objective="rank:ndcg", **xgb) if name == "xgb_rank" else XGBClassifier(**xgb)


@lru_cache(maxsize=1)
def sentence_labels():
    """The labels of the citation sentences of each link, as {(citing id, cited id): Counter of labels}."""
    if not SENTENCES.exists():
        return {}
    return {(r["citing"], r["cited"]): Counter(r["labels"]) for r in map(json.loads, SENTENCES.read_text().splitlines())}


def signals(engine, seeds):
    """Candidate ids and their signals, followed by the signals of two ablations: the cosine similarity of a
    candidate's bge-small vector to the mean vector of the library and to the closest saved paper, and the log of the
    number of positive and of negative sentences in which papers of the graph cite the candidate."""
    ids, x = candidates(engine, seeds)
    mine, library = engine.vectors[[engine.pos[p] for p in ids]], engine.vectors[[engine.pos[s] for s in seeds]]
    profile = library.mean(axis=0)
    profile /= np.linalg.norm(profile) or 1
    _, citers = citation_links(engine)
    labels = sentence_labels()
    said = np.array([[sum(labels.get((c, pid), Counter())[label] for c in citers.get(pid, ()))
                      for label in ("positive", "negative")] for pid in ids], float).reshape(len(ids), 2)
    return ids, np.column_stack([x, mine @ profile, (mine @ library.T).max(axis=1), np.log1p(said)])


def inputs(name, x):
    """The signals and their ranks. Two ablations add two signals each, and one drops the ranks."""
    x = x[:, [*range(len(SIGNALS)), *EXTRA.get(name, [])]]
    return x if name.endswith("_no_ranks") else with_ranks(x)


def fit(name, tasks):
    """Train on (candidate ids, signals, targets) tasks: a candidate is a positive example when it is a target."""
    model = learner(name)
    x = np.vstack([inputs(name, x) for _, x, _ in tasks])
    y = np.concatenate([[pid in targets for pid in ids] for ids, _, targets in tasks])
    if name == "xgb_rank":  # one group per task
        return model.fit(x, y, qid=np.repeat(np.arange(len(tasks)), [len(ids) for ids, _, _ in tasks]))
    return model.fit(x, y)


def scores(name, model, x):
    x = inputs(name, x)
    return model.predict_proba(x)[:, 1] if hasattr(model, "predict_proba") else model.predict(x)


def weights(model):
    """What the logistic regression learned: the weight of each input, on inputs scaled to unit variance."""
    names = [*SIGNALS, *(f"rank:{s}" for s in SIGNALS)]
    return dict(zip(names, (round(float(w), 3) for w in model[-1].coef_[0])))


def top_ten(ids, score, source=None):
    """The ten candidates with the best scores, without the paper whose references the task hides."""
    return [ids[i] for i in np.argsort(-score, kind="stable") if ids[i] != source][:10]


def validation_ndcg(score_of, tasks):
    """nDCG@10 of every validation task, computed as in the tests: a target outside the candidates is a miss."""
    return [ranking_metrics(top_ten(ids, score_of(x)), targets)["ndcg_at_10"] for ids, x, targets in tasks]


def training_tables(papers):
    """Every training task per cut year: its candidate ids, their signals and its targets."""
    tables = {}
    start = time.time()
    for cutoff in TRAIN_CUTOFFS:
        engine = cut_engine(papers, cutoff, vectors=True)
        last = min(cutoff + WINDOW, 2020)
        masks = MASKS if cutoff != VALIDATION_CUTOFF else MASKS[:1]
        tasks = list(masked_tasks(papers, engine, cutoff, last, masks)) + list(author_tasks(papers, engine, cutoff, last))
        tables[cutoff] = [(*signals(engine, seeds), set(targets)) for _, seeds, targets in tasks]
        print(f"cut {cutoff}: {len(tasks)} tasks, {time.time() - start:.0f}s", flush=True)
    return tables


def test_tasks(papers, without_test3, split):
    """Candidates and signals of every frozen test task, with the nDCG@10 of rank fusion and of the walk on the same
    task."""
    test1 = json.loads((ROOT / "artifacts/temporal_recovery.json").read_text())["observations"]
    test2 = json.loads((ROOT / "artifacts/author_next.json").read_text())["observations"]
    test3 = {t["source"]: t for t in json.loads((ROOT / "artifacts/random_split.json").read_text())["observations"]}

    def baselines(t):
        return t["methods"]["fusion"]["ndcg"], t["methods"]["walk"]["ndcg"]

    cut, full = cut_engine(papers, 2020, vectors=True), engine_with_vectors(without_test3)
    suites = {"test1": (cut, [(t["seeds"], t["targets"], *baselines(t), None) for t in test1]),
              "test2": (cut, [(t["seeds"], t["targets"], *baselines(t), None) for t in test2]),
              "test3": (full, [(t["seeds"], t["relevant"], *baselines(test3[t["paper_id"]]), t["paper_id"])
                               for t in split])}
    return {name: [(*signals(engine, seeds), set(targets), fusion, walk, source)
                   for seeds, targets, fusion, walk, source in tasks]
            for name, (engine, tasks) in suites.items()}


def paired(a, b):
    delta = list(np.array(a) - np.array(b))
    return dict(mean=float(np.mean(delta)), ci95=bootstrap_mean(delta))


def score(name, model, tasks):
    """Mean nDCG@10 and Hit@10 on the frozen tasks of one test, and the paired differences from rank fusion and the
    walk."""
    rows = []
    for ids, x, targets, fusion, walk, source in tasks:
        order = top_ten(ids, scores(name, model, x), source)
        rows.append((ranking_metrics(order, targets)["ndcg_at_10"], float(bool(set(order) & targets)), fusion, walk))
    a = np.array(rows)
    return dict(tasks=len(rows), ndcg=float(a[:, 0].mean()), hit=float(a[:, 1].mean()), fusion_ndcg=float(a[:, 2].mean()),
                minus_fusion=paired(a[:, 0], a[:, 2]), minus_walk=paired(a[:, 0], a[:, 3]), per_task=list(a[:, 0]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--compare-learners", action="store_true",
                        help="compare other learners, and the app learner without the ranks or with embedding signals")
    args = parser.parse_args()
    if args.compare_learners and not sentence_labels():
        raise SystemExit("The sentiment ablation needs labeled citation sentences: run make citations first")
    start = time.time()
    papers = [json.loads(line) for line in (ROOT / "data/papers.jsonl").open() if line.strip()]
    split = [json.loads(line) for line in (ROOT / "artifacts/recommendation_split.jsonl").open() if line.strip()]
    hidden = {(t["paper_id"], r) for t in split for r in t["relevant"]}
    without_test3 = [dict(p, references=[r for r in p.get("references", []) if (p["id"], r) not in hidden])
                     for p in papers]

    tables = training_tables(without_test3)
    counts = {cutoff: len(tasks) for cutoff, tasks in tables.items()}
    early = [c for c in TRAIN_CUTOFFS if c + WINDOW <= VALIDATION_CUTOFF]  # their tasks end before validation starts
    early_tasks = [task for c in early for task in tables[c]]
    all_tasks = [task for c in TRAIN_CUTOFFS for task in tables[c]]
    validation_tasks = tables[VALIDATION_CUTOFF]
    frozen = test_tasks(papers, without_test3, split)

    results = {}
    for name in LEARNERS if args.compare_learners else (APP_LEARNER,):
        early_model = fit(name, early_tasks)
        validation = validation_ndcg(lambda x: scores(name, early_model, x), validation_tasks)
        model = fit(name, all_tasks)
        test = {suite: score(name, model, tasks) for suite, tasks in frozen.items()}
        results[name] = dict(validation_ndcg=float(np.mean(validation)), validation_per_task=validation, test=test,
                             model=model)
        print(name, f"validation {np.mean(validation):.4f}",
              *(f"{s} {r['ndcg']:.3f} ({r['minus_fusion']['mean']:+.3f})" for s, r in test.items()), flush=True)

    def public(r):
        return dict(validation_ndcg=r["validation_ndcg"],
                    test={s: {k: v for k, v in t.items() if k != "per_task"} for s, t in r["test"].items()})

    if args.compare_learners:
        app = results[APP_LEARNER]
        walk = validation_ndcg(lambda x: x[:, SIGNALS.index("walk")], validation_tasks)  # the walk score alone
        out = dict(signals=SIGNALS, app_learner=APP_LEARNER, tasks_per_cutoff=counts,
                   validation_cutoff=VALIDATION_CUTOFF, validation_training_cutoffs=early,
                   learners={n: public(r) for n, r in results.items()},
                   walk_alone=dict(validation_ndcg=float(np.mean(walk)),
                                   validation_minus_app=paired(walk, app["validation_per_task"])))
        for n, r in results.items():  # paired difference from the learner of the app
            out["learners"][n]["validation_minus_app"] = paired(r["validation_per_task"], app["validation_per_task"])
            for s, t in r["test"].items():
                out["learners"][n]["test"][s]["minus_app"] = paired(t["per_task"], app["test"][s]["per_task"])
        (ROOT / "artifacts/ltr_learners.json").write_text(json.dumps(out, indent=2))
    else:
        out = dict(signals=SIGNALS, learner=APP_LEARNER, weights=weights(results[APP_LEARNER]["model"]),
                   tasks_per_cutoff=counts, validation_cutoff=VALIDATION_CUTOFF, validation_training_cutoffs=early,
                   **public(results[APP_LEARNER]))
        (ROOT / "artifacts/ltr_model.json").write_text(json.dumps(out, indent=2))
        with (ROOT / "artifacts/ltr_model.pkl").open("wb") as handle:
            pickle.dump(dict(model=results[APP_LEARNER]["model"], signals=SIGNALS), handle)
    print(f"done in {time.time() - start:.0f}s")


if __name__ == "__main__":
    main()
