"""Evaluation primitives: ranking metrics with binary relevance, a deterministic bootstrap, the runner the three
recommendation tests share, and the table of saved test results that the app, the figures and the report checks
read."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import hypergeom

from researchlens.embedding import document_vectors
from researchlens.mining import MiningEngine

VECTORS = Path(__file__).resolve().parents[1] / "artifacts/bge.npz"

METHODS = {
    "popular": "Popularity (PageRank)",
    "content": "Content (TF-IDF)",
    "ppr": "Personalized PageRank",
    "cocitation": "Cocitation",
    "walk": "Random walk (P3, time weighted)",
    "hybrid": "Hybrid (content + PPR)",
    "fusion": "Rank fusion",
    "ltr": "Learning to rank",
}
TESTS = ("Test 1, temporal split", "Test 2, author history", "Test 3, random split")
TEST_FILES = ("temporal_recovery.json", "author_next.json", "random_split.json")
BASELINES = ("popular", "content", "ppr", "cocitation", "walk", "hybrid", "fusion")
METRICS = ("ndcg", "precision", "map", "recall", "hit")
COMPARISONS = (("walk", "cocitation"), ("cocitation", "ppr"), ("cocitation", "content"), ("fusion", "hybrid"),
               ("fusion", "cocitation"), ("ltr", "walk"), ("ltr", "fusion"))


def engine_with_vectors(papers):
    """A MiningEngine with the embedding vectors of the search box, saved in artifacts/bge.npz, as the app builds it.
    A paper whose text changed is embedded again."""
    return MiningEngine(papers, document_vectors(papers, VECTORS)[0])


def year(paper):
    return int(paper.get("year") or 0)


def cut_engine(papers, cutoff, vectors=False):
    """The corpus as it was at the end of the cut year: only the papers published up to then, and their links. With
    vectors=True the engine also holds their embedding vectors."""
    kept = [p for p in papers if 0 < year(p) <= cutoff]
    return engine_with_vectors(kept) if vectors else MiningEngine(kept)


def ranking_metrics(ranked, relevant, k=10):
    relevant = set(relevant)
    if not relevant:
        raise ValueError("At least one relevant document is required")
    if len(ranked) != len(set(ranked)):
        raise ValueError("Ranking must not contain duplicate IDs")
    hits = np.array([x in relevant for x in ranked], dtype=float)
    top = hits[:k]
    discounts = 1 / np.log2(np.arange(2, len(top) + 2))
    ideal = np.sum(1 / np.log2(np.arange(2, min(k, len(relevant)) + 2)))
    found = np.flatnonzero(hits)
    return {
        "precision_at_10": float(top.sum() / k),
        "recall_at_10": float(top.sum() / len(relevant)),
        "ndcg_at_10": float((top * discounts).sum() / ideal),
        "map": float(sum(hits.cumsum()[i] / (i + 1) for i in found) / len(relevant)),
        "mrr": float(1 / (found[0] + 1)) if len(found) else 0.0,
    }


def uniform_random_metrics(candidate_count, target_count, eligible_targets=None, k=10):
    """Expected top-k scores for a uniform ranking without replacement."""
    eligible_targets = target_count if eligible_targets is None else eligible_targets
    if target_count < 1 or not 0 <= eligible_targets <= min(target_count, candidate_count) or k < 1:
        raise ValueError("Invalid candidate, target or cutoff counts")
    if eligible_targets == 0:
        return dict(ndcg=0.0, recall=0.0, hit=0.0)
    size = min(k, candidate_count)
    discounts = 1 / np.log2(np.arange(2, size + 2))
    ideal = (1 / np.log2(np.arange(2, min(k, target_count) + 2))).sum()
    relevance_probability = eligible_targets / candidate_count
    return dict(ndcg=float(relevance_probability * discounts.sum() / ideal),
                recall=size * relevance_probability / target_count,
                hit=float(hypergeom.sf(0, candidate_count, eligible_targets, size)))


def bootstrap_mean(values, seed=42, samples=2000, groups=None):
    """95% percentile interval of the mean over resampled observations. With groups, whole groups are resampled, for
    observations that are not independent, such as several tasks of one paper."""
    a = np.asarray(values, dtype=float)
    if not len(a):
        raise ValueError("No observations")
    rng = np.random.default_rng(seed)
    if groups is None:
        means = a[rng.integers(0, len(a), (samples, len(a)))].mean(axis=1)
    else:
        members = {}
        for value, group in zip(a, groups):
            members.setdefault(group, []).append(value)
        sums, sizes = np.array([sum(m) for m in members.values()]), np.array([len(m) for m in members.values()])
        pick = rng.integers(0, len(sums), (samples, len(sums)))
        means = sums[pick].sum(axis=1) / sizes[pick].sum(axis=1)
    return [float(x) for x in np.quantile(means, [0.025, 0.975])]


def summarize(rows, metrics):
    result = []
    for method in dict.fromkeys(r["method"] for r in rows):
        subset = [r for r in rows if r["method"] == method]
        summary = {"method": method, "n": len(subset)}
        for metric in metrics:
            values = [r[metric] for r in subset]
            summary[metric] = float(np.mean(values))
            summary[metric + "_ci95"] = bootstrap_mean(values)
        result.append(summary)
    return result


def run_task(engine, seeds, targets, ltr, exclude=None):
    """Top ten of every method through the app's recommend(), scored against the hidden targets. ltr is the
    trained LTRModel. exclude is a paper that must not count, such as the paper whose links Test 3 hid."""
    results = {}
    for method in BASELINES + ("ltr",):
        items = engine.recommend(seeds, 11, method, 0, ltr)["items"]
        top10 = [item["id"] for item in items if item["id"] != exclude][:10]
        m = ranking_metrics(top10, targets)
        results[method] = dict(top10=top10, ndcg=m["ndcg_at_10"], precision=m["precision_at_10"], map=m["map"],
                               recall=m["recall_at_10"], hit=float(bool(set(top10) & set(targets))))
    return results


def summarize_tasks(observations):
    """Mean of every metric per method, and paired nDCG@10 differences with 95% bootstrap intervals."""
    methods = observations[0]["methods"]
    summary = {m: {k: float(np.mean([t["methods"][m][k] for t in observations])) for k in METRICS} for m in methods}
    paired = {}
    for a, b in COMPARISONS:
        if a in methods and b in methods:
            delta = [t["methods"][a]["ndcg"] - t["methods"][b]["ndcg"] for t in observations]
            paired[f"{a}_minus_{b}"] = dict(mean=float(np.mean(delta)), ci95=bootstrap_mean(delta))
    return summary, paired


def results_table(artifacts):
    """Every metric of every method on the three tests, read from the result files in artifacts."""
    tests = [json.loads((artifacts / name).read_text())["summary"] for name in TEST_FILES]
    return [dict(method=m, label=label, **{k: [t[m][k] for t in tests] for k in METRICS})
            for m, label in METHODS.items()]
