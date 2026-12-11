"""Learning to rank: a logistic regression scores how likely each candidate is the next paper to read.

The candidates are the 300 best papers of the hybrid score and every paper linked to a saved paper by a citation
or by a paper that cites both. Each candidate gets nine signals from the citation graph and the text.
scripts/train_ltr.py trains the model on tasks built from older snapshots of the citation graph, so it needs no
manual labels."""
import pickle
import warnings
from weakref import WeakKeyDictionary

import numpy as np
from sklearn.exceptions import InconsistentVersionWarning
from scipy.stats import rankdata

SIGNALS = ("cocitation", "walk", "content", "personalized_pagerank", "cited_by_saved", "cites_saved",
           "shared_references", "citation_count", "age")
POOL = 300  # candidates taken from the hybrid score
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


def candidates(engine, seeds, scores=None):
    """Candidate ids and one row of signals per candidate, in SIGNALS order. scores holds the content, personalized
    PageRank, walk and cocitation scores if already known."""
    content, ppr, walk, cociting = scores or engine.base_scores(seeds)
    refs, citers = citation_links(engine)
    saved = set(seeds)
    pool = set(np.argsort(-(0.7 * content + 0.3 * ppr))[:POOL]) | {engine.pos[c] for c in cociting}
    for s in saved:
        pool |= {engine.pos[x] for x in refs.get(s, set()) | citers.get(s, set())}
    ids = [engine.ids[i] for i in sorted(pool) if engine.ids[i] not in saved]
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
    return ids, np.array(rows, float).reshape(len(ids), len(SIGNALS))


def with_ranks(x):
    """Append each signal's percentile rank among the candidates of the task, which does not depend on how big the
    graph is."""
    return np.column_stack([x, rankdata(x, axis=0) / len(x)]) if len(x) else x


class LTRModel:
    def __init__(self, model):
        self.model = model

    @classmethod
    def load(cls, path):
        with open(path, "rb") as source:
            saved = pickle.load(source)
        if tuple(saved["signals"]) != SIGNALS:
            raise ValueError("This learning to rank model was trained on other signals")
        return cls(saved["model"])

    @classmethod
    def load_for_serving(cls, path):
        """Validate the serialized estimator and one prediction in the serving environment."""
        with warnings.catch_warnings():
            warnings.simplefilter("error", InconsistentVersionWarning)
            ranker = cls.load(path)
        prediction = ranker.model.predict_proba(np.zeros((1, 2 * len(SIGNALS))))
        if prediction.shape != (1, 2) or not np.isfinite(prediction).all():
            raise ValueError("The ranking model returned an invalid probability")
        return ranker

    def rank(self, engine, seeds, scores=None):
        """Candidate ids, the model's score and the signals behind each score."""
        ids, x = candidates(engine, seeds, scores)
        return ids, self.model.predict_proba(with_ranks(x))[:, 1], x
