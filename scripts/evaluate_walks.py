"""Random walk recommenders from the recommender systems literature, against plain cocitation.

Every method starts from the saved papers and walks the citation graph: to the papers that cite a saved paper, then
to the papers those cite. They differ in how they weigh the paths.

    cocitation   one vote per citing paper (Small, 1973)
    P3           two uniform random steps, saved paper -> citing paper -> cited paper (Cooper et al., 2014)
    RP3beta      P3 divided by the candidate's citation count to the power beta (Paudel et al., 2017)
    SALSA        the same two steps repeated, with restart at the saved papers (Lempel and Moran, 2000;
                 personalized as in Twitter's Who to Follow, Gupta et al., 2013)
    EASE         item to item weights from a ridge regression on the reference lists (Steck, 2019)
    P3 + time    P3 where a citing paper counts half as much for every h years of age (Ding and Li, 2005)

Each setting is chosen on the validation cut 2018 (the same 219 tasks that chose the learning to rank model),
and the chosen walk becomes the walk of the app. Writes artifacts/walk_selection.json.
Run: uv run python -m scripts.evaluate_walks"""
import json
from pathlib import Path

import numpy as np
import scipy.sparse as sp

from researchlens.evaluation import bootstrap_mean, ranking_metrics
from researchlens.mining import MiningEngine, co_citation_ranking
from scripts.train_ltr import author_tasks, masked_tasks
from scripts.evaluate_author_next import year

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = [("cocitation", {}), ("p3", {})]
SETTINGS += [("rp3beta", {"beta": b}) for b in (0.25, 0.5)]
SETTINGS += [("salsa", {"restart": r}) for r in (0.5, 0.25)]
SETTINGS += [("ease", {"lam": lam}) for lam in (5, 20, 100)]
SETTINGS += [("p3", {"half_life": h}) for h in (2, 4, 8)]


class Walks:
    """The citation graph of one engine as a sparse matrix, links[q, c] = 1 when paper q cites paper c."""

    def __init__(self, engine):
        self.engine = engine
        self.links = engine.links
        self.cited_by = np.maximum(np.asarray(self.links.sum(axis=0)).ravel(), 1)
        self.references = np.maximum(np.asarray(self.links.sum(axis=1)).ravel(), 1)
        self.ease_weights = {}

    def scores(self, seeds, method, beta=0.0, restart=1.0, lam=None, half_life=None):
        start = np.zeros(len(self.engine.ids))
        start[[self.engine.pos[s] for s in seeds]] = 1
        if method == "ease":
            return start @ self.ease(lam)
        if method == "p3" and half_life:
            return self.engine.walk_scores(seeds, half_life)
        total, mass = np.zeros_like(start), start
        for _ in range(1 if method != "salsa" else 20):
            mass = self.links.T @ ((self.links @ (mass / self.cited_by)) / self.references)
            total += mass
            mass = (1 - restart) * mass
        return total / self.cited_by ** beta

    def ease(self, lam):
        if lam not in self.ease_weights:
            gram = (self.links.T @ self.links).toarray()
            gram[np.diag_indices_from(gram)] += lam
            inverse = np.linalg.inv(gram)
            weights = -inverse / np.diag(inverse)
            weights[np.diag_indices_from(weights)] = 0
            self.ease_weights[lam] = weights
        return self.ease_weights[lam]


def ndcg(walks, tasks, method, options):
    """nDCG@10 per task. A method ranks only the papers it scores above zero, as the app does. Cocitation is the
    ranking of the app itself."""
    values = []
    for seeds, targets, leave_out in tasks:
        if method == "cocitation":
            order = co_citation_ranking(walks.engine.cociting_papers(seeds))
        else:
            scores = walks.scores(seeds, method, **options)
            order = [walks.engine.ids[i] for i in np.argsort(-scores, kind="stable") if scores[i] > 0]
        banned = set(seeds) | {leave_out}
        values.append(ranking_metrics([pid for pid in order if pid not in banned][:10], targets)["ndcg_at_10"])
    return values


def main():
    papers = [json.loads(line) for line in (ROOT / "data/papers.jsonl").open() if line.strip()]
    split = [json.loads(line) for line in (ROOT / "artifacts/recommendation_split.jsonl").open() if line.strip()]
    hidden = {(t["paper_id"], r) for t in split for r in t["relevant"]}
    without_test3 = [dict(p, references=[r for r in p.get("references", []) if (p["id"], r) not in hidden])
                     for p in papers]

    class Cut:  # what masked_tasks and author_tasks read from a cut graph
        def __init__(self, cutoff):
            self.cutoff = cutoff
            self.engine = MiningEngine([p for p in without_test3 if 0 < year(p) <= cutoff])

    validation = Cut(2018)
    tasks = [(s, set(t), None) for s, t in masked_tasks(without_test3, validation, 2020, ("a",))]
    tasks += [(s, set(t), None) for s, t in author_tasks(without_test3, validation, 2020)]
    cut_2020 = MiningEngine([p for p in papers if 0 < year(p) <= 2020])
    test1 = json.loads((ROOT / "artifacts/temporal_recovery.json").read_text())["observations"]
    test2 = json.loads((ROOT / "artifacts/author_next.json").read_text())["observations"]
    suites = {
        "validation": (Walks(validation.engine), tasks),
        "test1": (Walks(cut_2020), [(t["seeds"], set(t["targets"]), None) for t in test1]),
        "test2": (Walks(cut_2020), [(t["seeds"], set(t["targets"]), None) for t in test2]),
        "test3": (Walks(MiningEngine(without_test3)), [(t["seeds"], set(t["relevant"]), t["paper_id"]) for t in split]),
    }
    rows = []
    for method, options in SETTINGS:
        per_task = {name: ndcg(walks, suite_tasks, method, options) for name, (walks, suite_tasks) in suites.items()}
        rows.append(dict(method=method, options=options, per_task=per_task,
                         **{name: float(np.mean(v)) for name, v in per_task.items()}))
        print(method, options, " ".join(f"{k} {rows[-1][k]:.3f}" for k in suites), flush=True)
    best = max(rows[1:], key=lambda r: r["validation"])  # chosen on validation only
    paired = {name: dict(zip(("mean", "ci95"), (float(np.mean(d)), bootstrap_mean(d))))
              for name in ("test1", "test2", "test3")
              for d in [np.subtract(best["per_task"][name], rows[0]["per_task"][name])]}
    result = dict(validation_tasks=len(tasks), chosen=dict(method=best["method"], options=best["options"]),
                  chosen_minus_cocitation=paired,
                  settings=[{k: v for k, v in r.items() if k != "per_task"} for r in rows])
    (ROOT / "artifacts/walk_selection.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "settings"}, indent=2))


if __name__ == "__main__":
    main()
