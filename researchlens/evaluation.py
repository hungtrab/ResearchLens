"""Evaluation primitives: ranking metrics with binary relevance, a deterministic bootstrap, the runner the three
recommendation tests share, and the table of saved test results that the app, the figures and the report checks
read."""
import json

import numpy as np

METHODS = {
    "popular": "Popularity (PageRank)",
    "content": "Text similarity (TF-IDF)",
    "graph": "Network closeness (PPR)",
    "cocitation": "Cocitation",
    "hybrid": "Hybrid (text + network)",
    "fusion": "Rank fusion",
    "decision": "Decision model",
    "decision_topic": "Decision model + topic",
}
TESTS = ("Test 1, past to future", "Test 2, next reading", "Test 3, random links")
TEST_FILES = ("temporal_recovery.json", "author_next.json", "holdout_fusion.json")
BASELINES = ("popular", "content", "graph", "cocitation", "hybrid", "fusion")
METRICS = ("ndcg", "precision", "map", "recall", "hit")
COMPARISONS = (("fusion", "hybrid"), ("fusion", "cocitation"), ("cocitation", "graph"), ("cocitation", "content"),
               ("decision", "fusion"), ("decision_topic", "fusion"))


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


def bootstrap_mean(values, seed=42, samples=2000):
    """95% percentile interval of the mean over resampled observations."""
    a = np.asarray(values, dtype=float)
    if not len(a):
        raise ValueError("No observations")
    rng = np.random.default_rng(seed)
    means = a[rng.integers(0, len(a), (samples, len(a)))].mean(axis=1)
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


def run_task(engine, seeds, targets, models, topic=None, exclude=None):
    """Top ten of every method through the app's recommend(), scored against the hidden targets.

    models maps "decision" and "decision_topic" to trained DecisionModels; only "decision_topic" reads the topic.
    exclude is a paper that must not count, such as the paper whose links Test 3 hid."""
    results = {}
    for method in BASELINES + tuple(models):
        if method in models:
            query = topic if method == "decision_topic" else None
            items = engine.recommend(seeds, 11, "decision", 0, models[method], query)["items"]
        else:
            items = engine.recommend(seeds, 11, method, 0)["items"]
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
