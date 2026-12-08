"""Learning to rank: a gradient boosting model scores how likely each candidate is the next paper to read.

The candidates are the 300 best papers of the hybrid score and every paper linked to a saved paper by a citation
or by a paper that cites both. Each candidate gets eleven signals from the citation graph, the text and the
embedding model. scripts/train_ltr.py trains the model on tasks built from older snapshots of the citation graph,
so it needs no manual labels."""
import pickle
from functools import lru_cache

import numpy as np
from scipy.stats import rankdata
from threadpoolctl import threadpool_limits

SIGNALS = ("cocitation", "walk", "content", "personalized_pagerank", "cited_by_saved", "cites_saved",
           "shared_references", "citation_count", "age", "embedding_profile", "embedding_closest")
POOL = 300  # candidates taken from the hybrid score


@lru_cache(maxsize=4)
def citation_links(engine):
    """References and citing papers inside the corpus, keyed by paper id. An engine never changes after it is built
    (an import builds a new one), so the links are computed once per engine."""
    ids = set(engine.ids)
    refs = {p["id"]: set(p.get("references", [])) & ids for p in engine.papers}
    citers = {}
    for source, targets in refs.items():
        for target in targets:
            citers.setdefault(target, set()).add(source)
    return refs, citers


def candidates(engine, seeds, vectors, scores=None):
    """Candidate ids and one row of signals per candidate, in SIGNALS order. vectors holds one embedding per paper
    in engine order, and scores the content, personalized PageRank, walk and cocitation scores if already known."""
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
    mine, library = vectors[at], vectors[[engine.pos[s] for s in seeds]]
    profile = library.mean(axis=0)
    profile /= np.linalg.norm(profile) or 1
    return ids, np.column_stack([np.array(rows, float).reshape(len(ids), 9), mine @ profile,
                                 (mine @ library.T).max(axis=1)])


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

    def rank(self, engine, seeds, scores=None):
        """Candidate ids, the model's score and the signals behind each score. The engine must have the embedding
        vectors of its papers."""
        if engine.vectors is None:
            raise ValueError("The learning to rank model needs the embedding vectors")
        ids, x = candidates(engine, seeds, engine.vectors, scores)
        # One OpenMP thread: a few hundred rows gain little from more, and right after the PageRank step the
        # OpenMP and BLAS pools spin against each other (p50 145 ms with all threads, 78 ms with one).
        with threadpool_limits(1, user_api="openmp"):
            score = self.model.predict_proba(with_ranks(x))[:, 1]
        return ids, score, x
