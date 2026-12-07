"""Evaluation primitives: ranking metrics with binary relevance, a deterministic bootstrap, and the table of saved
test results that the app, the figures and the report checks share."""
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


def results_table(artifacts):
    """nDCG@10 and Hit@10 of every method on the three tests, read from the result files in artifacts."""
    def load(name):
        return json.loads((artifacts / name).read_text())

    temporal, author, holdout = load("temporal_recovery.json"), load("author_next.json"), load("holdout_fusion.json")
    model, topic = load("decision_model.json")["test"], load("decision_query_model.json")["test"]
    per_test = [
        {m: (s["ndcg"], s["hit"]) for m, s in temporal["summary"].items()},
        {m: (s["ndcg"], s["hit"]) for m, s in author["summary"].items()},
        {m: (holdout["ndcg_at_10"][m], holdout["hits"][m]["hit10"]) for m in holdout["ndcg_at_10"]},
    ]
    for scores, suite in zip(per_test, ("E2", "E2b", "E3")):
        scores.setdefault("decision", (model[suite]["ndcg"], model[suite]["hit"]))
        scores.setdefault("decision_topic", (topic[suite]["ndcg"], topic[suite]["hit"]))
    return [{"method": m, "label": label, "ndcg": [s[m][0] for s in per_test], "hit": [s[m][1] for s in per_test]}
            for m, label in METHODS.items()]
