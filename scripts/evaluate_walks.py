"""Recommenders for implicit feedback from the recommender systems literature, against plain cocitation.

The citation graph is the feedback matrix: a citing paper is a user and the papers it cites are its items. The
saved papers form a new user, and every method scores the other papers for it.

    cocitation   one vote per paper that cites a candidate together with a saved paper (Small, 1973)
    P3           two uniform random steps, saved paper -> citing paper -> cited paper (Cooper et al., 2014)
    RP3beta      P3 divided by the candidate's citation count to the power beta (Paudel et al., 2017)
    SALSA        the same two steps repeated, with restart at the saved papers (Lempel and Moran, 2000;
                 personalized as in Twitter's Who to Follow, Gupta et al., 2013)
    P3 + time    P3 where a citing paper counts half as much for every h years of age (Ding and Li, 2005)
    EASE         a linear item to item model, a ridge regression of each item on the others (Steck, 2019)
    iALS         matrix factorization for implicit feedback (Hu, Koren and Volinsky, 2008); the saved papers are
                 folded in as a new user

Every setting is chosen on the validation cut 2018 (the 219 tasks that also chose the learning to rank model), and
the best one on validation becomes the walk of the app. Writes artifacts/walk_selection.json.
Run: uv run python -m scripts.evaluate_walks"""
import json
from pathlib import Path

import numpy as np

from researchlens.evaluation import bootstrap_mean, cut_engine, engine_with_vectors, ranking_metrics
from researchlens.mining import co_citation_ranking
from scripts.train_ltr import author_tasks, masked_tasks

ROOT = Path(__file__).resolve().parents[1]
SETTINGS = [("cocitation", {}), ("p3", {})]
SETTINGS += [("rp3beta", {"beta": b}) for b in (0.25, 0.5)]
SETTINGS += [("salsa", {"restart": r}) for r in (0.5, 0.25)]
SETTINGS += [("ease", {"lam": lam}) for lam in (5, 20, 100)]
SETTINGS += [("ials", {"factors": k, "reg": r}) for k, r in ((32, 1), (64, 10), (128, 10))]
SETTINGS += [("p3", {"half_life": h}) for h in (2, 4, 8)]
ALPHA = 10  # iALS confidence of an observed citation: 1 + ALPHA, against 1 for every other pair


def als_step(rows, other, reg):
    """The factors of every row, given the factors of the other side (Hu et al., 2008, equation 4)."""
    gram = other.T @ other + reg * np.eye(other.shape[1])
    factors = np.zeros((rows.shape[0], other.shape[1]))
    for r in range(rows.shape[0]):
        seen = other[rows.indices[rows.indptr[r]:rows.indptr[r + 1]]]
        if len(seen):
            factors[r] = np.linalg.solve(gram + ALPHA * seen.T @ seen, (1 + ALPHA) * seen.sum(axis=0))
    return factors


class Recommenders:
    """The citation graph of one engine as a sparse matrix, links[q, c] = 1 when paper q cites paper c."""

    def __init__(self, engine):
        self.engine = engine
        self.links = engine.links.tocsr()
        self.cited_by = np.maximum(np.asarray(self.links.sum(axis=0)).ravel(), 1)
        self.references = np.maximum(np.asarray(self.links.sum(axis=1)).ravel(), 1)
        self.fitted = {}

    def scores(self, seeds, method, beta=0.0, restart=1.0, lam=None, half_life=None, factors=None, reg=None):
        start = np.zeros(len(self.engine.ids))
        start[[self.engine.pos[s] for s in seeds]] = 1
        if method == "ease":
            return start @ self.ease(lam)
        if method == "ials":
            items = self.ials(factors, reg)
            seen = items[start > 0]
            user = np.linalg.solve(items.T @ items + reg * np.eye(factors) + ALPHA * seen.T @ seen,
                                   (1 + ALPHA) * seen.sum(axis=0))
            return items @ user
        if method == "p3" and half_life:
            return self.engine.walk_scores(seeds, half_life)
        total, mass = np.zeros_like(start), start
        for _ in range(1 if method != "salsa" else 20):
            mass = self.links.T @ ((self.links @ (mass / self.cited_by)) / self.references)
            total += mass
            mass = (1 - restart) * mass
        return total / self.cited_by ** beta

    def ease(self, lam):
        """EASE item weights: B = I - P / diag(P) with P = (X'X + lam I)^-1, and a zero diagonal."""
        if ("ease", lam) not in self.fitted:
            gram = (self.links.T @ self.links).toarray()
            gram[np.diag_indices_from(gram)] += lam
            inverse = np.linalg.inv(gram)
            weights = -inverse / np.diag(inverse)
            weights[np.diag_indices_from(weights)] = 0
            self.fitted["ease", lam] = weights
        return self.fitted["ease", lam]

    def ials(self, factors, reg, iterations=15):
        """iALS item factors after alternating between the citing papers and the cited papers."""
        if ("ials", factors, reg) not in self.fitted:
            rng = np.random.default_rng(42)
            items = rng.normal(0, 0.01, (self.links.shape[1], factors))
            by_item = self.links.T.tocsr()
            for _ in range(iterations):
                users = als_step(self.links, items, reg)
                items = als_step(by_item, users, reg)
            self.fitted["ials", factors, reg] = items
        return self.fitted["ials", factors, reg]


def ndcg(recommenders, tasks, method, options):
    """nDCG@10 per task. A method ranks only the papers it scores above zero, as the app does. Cocitation is the
    ranking of the app itself."""
    values = []
    for seeds, targets, leave_out in tasks:
        if method == "cocitation":
            order = co_citation_ranking(recommenders.engine.cociting_papers(seeds))
        else:
            scores = recommenders.scores(seeds, method, **options)
            order = [recommenders.engine.ids[i] for i in np.argsort(-scores, kind="stable") if scores[i] > 0]
        banned = set(seeds) | {leave_out}
        values.append(ranking_metrics([pid for pid in order if pid not in banned][:10], targets)["ndcg_at_10"])
    return values


def main():
    papers = [json.loads(line) for line in (ROOT / "data/papers.jsonl").open() if line.strip()]
    split = [json.loads(line) for line in (ROOT / "artifacts/recommendation_split.jsonl").open() if line.strip()]
    hidden = {(t["paper_id"], r) for t in split for r in t["relevant"]}
    without_test3 = [dict(p, references=[r for r in p.get("references", []) if (p["id"], r) not in hidden])
                     for p in papers]

    validation = cut_engine(without_test3, 2018)
    tasks = [(s, set(t), None) for s, t in masked_tasks(without_test3, validation, 2018, 2020, ("a",))]
    tasks += [(s, set(t), None) for s, t in author_tasks(without_test3, validation, 2018, 2020)]
    cut_2020 = Recommenders(cut_engine(papers, 2020))
    test1 = json.loads((ROOT / "artifacts/temporal_recovery.json").read_text())["observations"]
    test2 = json.loads((ROOT / "artifacts/author_next.json").read_text())["observations"]
    suites = {
        "validation": (Recommenders(validation), tasks),
        "test1": (cut_2020, [(t["seeds"], set(t["targets"]), None) for t in test1]),
        "test2": (cut_2020, [(t["seeds"], set(t["targets"]), None) for t in test2]),
        "test3": (Recommenders(engine_with_vectors(without_test3)),
                  [(t["seeds"], set(t["relevant"]), t["paper_id"]) for t in split]),
    }
    rows = []
    for method, options in SETTINGS:
        per_task = {name: ndcg(model, suite_tasks, method, options) for name, (model, suite_tasks) in suites.items()}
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
