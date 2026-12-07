"""Test 1 (E2), past to future: the graph keeps only papers up to the cut year. For each later paper with at least
six references in that graph, a third of its references are hidden and the rest are the saved library.

    uv run python scripts/evaluate_temporal.py                # cut year 2020, the main test
    uv run python scripts/evaluate_temporal.py --cutoff 2021  # the same test with another cut year

The decision models were trained on graphs cut at 2010-2018 with tasks from papers up to 2020, so cut years
from 2020 on never test on a paper seen in training."""
import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np

from researchlens.decision import DecisionModel
from researchlens.evaluation import bootstrap_mean, ranking_metrics
from researchlens.mining import MiningEngine

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("popular", "content", "graph", "hybrid", "cocitation", "fusion")


def paired_delta(observations, treatment, baseline):
    delta = [t["methods"][treatment]["ndcg"] - t["methods"][baseline]["ndcg"] for t in observations]
    return dict(mean=float(np.mean(delta)), ci95=bootstrap_mean(delta))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cutoff", type=int, default=2020)
    cutoff = parser.parse_args().cutoff
    path = ROOT / "data/papers.jsonl"
    with path.open() as source:
        papers = [json.loads(line) for line in source if line.strip()]
    historical = [p for p in papers if 0 < (p.get("year") or 0) <= cutoff]
    engine = MiningEngine(historical)
    candidates = set(engine.ids)
    vectors = ROOT / "artifacts/specter.npz"
    models = {"decision": (DecisionModel.load(ROOT / "artifacts/decision_model.pkl", vectors), False),
              "decision_topic": (DecisionModel.load(ROOT / "artifacts/decision_query_model.pkl", vectors), True)}
    observations = []
    for paper in sorted(papers, key=lambda p: p["id"]):
        if (paper.get("year") or 0) <= cutoff:
            continue
        references = sorted(candidates.intersection(paper.get("references", [])))
        if len(references) < 6:
            continue
        rng = random.Random(f"42:{paper['id']}")
        hidden = set(rng.sample(references, len(references) // 3))
        seeds = sorted(set(references) - hidden)
        task = dict(source=paper["id"], year=paper["year"], seeds=seeds, targets=sorted(hidden), methods={})
        for method in METHODS:
            result = engine.recommend(seeds, limit=10, method=method, diversity=0)
            ranked = [p["id"] for p in result["items"]]
            assert not set(ranked).intersection(seeds) and set(ranked) <= candidates
            metrics = ranking_metrics(ranked, hidden)
            task["methods"][method] = dict(top10=ranked, ndcg=metrics["ndcg_at_10"], recall=metrics["recall_at_10"])
        for name, (model, reads_topic) in models.items():
            topic = paper["title"] + " " + (paper.get("abstract") or "") if reads_topic else None
            ranked = [p["id"] for p in engine.recommend(seeds, 10, "decision", 0, model, topic)["items"]]
            metrics = ranking_metrics(ranked, hidden)
            task["methods"][name] = dict(top10=ranked, ndcg=metrics["ndcg_at_10"], recall=metrics["recall_at_10"])
        observations.append(task)

    names = METHODS + tuple(models)
    summary = {}
    for method in names:
        rows = [t["methods"][method] for t in observations]
        summary[method] = {k: float(np.mean([r[k] for r in rows])) for k in ("ndcg", "recall")}
        summary[method]["hit"] = float(np.mean([bool(set(r["top10"]) & set(t["targets"]))
                                                for r, t in zip(rows, observations)]))
    result = dict(cutoff_year=cutoff, corpus_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  historical_papers=len(historical), historical_edges=engine.graph.number_of_edges(),
                  tasks=len(observations), hidden_edges=sum(len(t["targets"]) for t in observations),
                  summary=summary,
                  paired_cocitation_minus_ppr=paired_delta(observations, "cocitation", "graph"),
                  paired_fusion_minus_hybrid=paired_delta(observations, "fusion", "hybrid"),
                  paired_fusion_minus_cocitation=paired_delta(observations, "fusion", "cocitation"),
                  **{f"paired_{m}_minus_fusion": paired_delta(observations, m, "fusion") for m in models},
                  observations=observations)
    name = "temporal_recovery.json" if cutoff == 2020 else f"temporal_recovery_{cutoff}.json"
    (ROOT / "artifacts" / name).write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "observations"}, indent=2))


if __name__ == "__main__":
    main()
