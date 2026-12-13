"""Learning to rank: a logistic regression scores how likely each candidate is the next paper to read.

The expanded model also retrieves the best candidates by normalized bibliographic coupling and reads that
score as a ranking signal. Both models train on tasks built from older snapshots of the citation graph."""
import pickle
import warnings
from weakref import WeakKeyDictionary

import numpy as np
from sklearn.exceptions import InconsistentVersionWarning
from scipy.stats import rankdata

SIGNALS = ("cocitation", "walk", "content", "personalized_pagerank", "cited_by_saved", "cites_saved",
           "shared_references", "citation_count", "age")
COUPLING_SIGNALS = (*SIGNALS, "bibliographic_coupling")
POOL = 300  # candidates taken from the hybrid score
COUPLING_POOL = 300
_LINKS_CACHE: WeakKeyDictionary = WeakKeyDictionary()


def citation_links(engine):
    """References and citing papers inside the corpus, keyed by paper id. Cached weakly per engine so replaced
    engines after dynamic imports can be garbage-collected."""
    cached = _LINKS_CACHE.get(engine)
    if cached is not None:
        return cached
    ids = set(engine.ids)
    refs = {p["id"]: set(p.get("references", [])) & ids for p in engine.papers}
    citers = {}
    for source, targets in refs.items():
        for target in targets:
            citers.setdefault(target, set()).add(source)
    result = (refs, citers)
    _LINKS_CACHE[engine] = result
    return result


def candidates(engine, seeds, scores=None, *, coupling=False, pool_ids=None):
    """Candidate ids and rows in model signal order. Reuse graph and text scores when provided."""
    content, ppr, walk, cociting = scores or engine.base_scores(seeds)
    refs, citers = citation_links(engine)
    saved = set(seeds)
    if coupling:
        coupled = engine.coupling_scores(seeds)
    if pool_ids is None:
        pool = set(np.argsort(-(0.7 * content + 0.3 * ppr))[:POOL]) | {engine.pos[c] for c in cociting}
        for s in saved:
            pool.update(engine.pos[pid] for pid in refs.get(s, set()) | citers.get(s, set()))
        if coupling:
            matches = np.flatnonzero(coupled)
            ranked = matches[np.argsort(-coupled[matches], kind="stable")[:COUPLING_POOL]]
            pool.update(ranked)
        pool_ids = [engine.ids[i] for i in sorted(pool)]
    ids = [pid for pid in pool_ids if pid not in saved]
    at = [engine.pos[pid] for pid in ids]

    saved_refs = {}
    for s in saved:
        for ref in refs.get(s, ()):
            saved_refs[ref] = saved_refs.get(ref, 0) + 1
    now = engine.years.max()
    rows = [[np.log1p(len(cociting.get(pid, []))),
             walk[i],
             content[i],
             ppr[i],
             sum(pid in refs.get(s, ()) for s in saved),
             sum(pid in citers.get(s, ()) for s in saved),
             np.log1p(sum(saved_refs.get(r, 0) for r in refs.get(pid, ()))),
             np.log1p(len(citers.get(pid, ()))),
             now - engine.years[i]] for pid, i in zip(ids, at)]
    x = np.array(rows, float).reshape(len(ids), len(SIGNALS))
    return ids, np.column_stack((x, coupled[at])) if coupling else x


def with_ranks(x):
    """Append each signal's percentile rank among the candidates of the task, which does not depend on how big the
    graph is."""
    return np.column_stack([x, rankdata(x, axis=0) / len(x)]) if len(x) else x


class LTRModel:
    def __init__(self, model, signals=SIGNALS):
        self.model = model
        self.signals = signals

    @property
    def uses_coupling(self):
        return self.signals == COUPLING_SIGNALS

    @classmethod
    def load(cls, path):
        with open(path, "rb") as source:
            saved = pickle.load(source)
        signals = tuple(saved["signals"])
        if signals not in (SIGNALS, COUPLING_SIGNALS):
            raise ValueError("This learning to rank model was trained on other signals")
        return cls(saved["model"], signals)

    @classmethod
    def load_for_serving(cls, path):
        """Validate the serialized estimator and one prediction in the serving environment."""
        with warnings.catch_warnings():
            warnings.simplefilter("error", InconsistentVersionWarning)
            ranker = cls.load(path)
        prediction = ranker.model.predict_proba(np.zeros((1, 2 * len(ranker.signals))))
        if prediction.shape != (1, 2) or not np.isfinite(prediction).all():
            raise ValueError("The ranking model returned an invalid probability")
        return ranker

    def rank(self, engine, seeds, scores=None, *, pool_ids=None):
        """Candidate ids, the model's score and the signals behind each score."""
        ids, x = candidates(engine, seeds, scores, coupling=self.uses_coupling, pool_ids=pool_ids)
        probability = self.model.predict_proba(with_ranks(x))[:, 1] if ids else np.empty(0)
        return ids, probability, x
