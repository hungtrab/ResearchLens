"""Test 1 (E2), past to future: the graph keeps only papers up to the cut year. For each later paper with at least
six references in that graph, a third of its references are hidden and the rest are the saved library.

    uv run python scripts/evaluate_temporal.py                # cut year 2020, the main test
    uv run python scripts/evaluate_temporal.py --cutoff 2021  # the same test with another cut year
    uv run python scripts/evaluate_temporal.py --with-arxiv   # missing abstracts filled from the arXiv crawl

The decision models were trained on graphs cut at 2010-2018 with tasks from papers up to 2020, so cut years
from 2020 on never test on a paper seen in training."""
import argparse
import hashlib
import json
import random
from pathlib import Path

from researchlens.decision import DecisionModel
from researchlens.evaluation import bootstrap_mean, run_task, summarize_tasks
from researchlens.mining import MiningEngine

ROOT = Path(__file__).resolve().parents[1]


def load_models():
    vectors = ROOT / "artifacts/specter.npz"
    return {name: DecisionModel.load(ROOT / f"artifacts/{file}.pkl", vectors)
            for name, file in (("decision", "decision_model"), ("decision_topic", "decision_query_model"))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cutoff", type=int, default=2020)
    parser.add_argument("--with-arxiv", action="store_true", help="fill missing abstracts from data/arxiv.jsonl")
    args = parser.parse_args()
    cutoff = args.cutoff
    path = ROOT / "data/papers.jsonl"
    with path.open() as source:
        papers = [json.loads(line) for line in source if line.strip()]
    filled = {}
    if args.with_arxiv:  # only the text changes; the SPECTER vectors stay those of the snapshot
        found = {r["id"]: r["abstract"] for r in map(json.loads, (ROOT / "data/arxiv.jsonl").open())}
        filled = {p["id"]: found[p["id"]] for p in papers if not (p.get("abstract") or "").strip() and found.get(p["id"])}
        papers = [dict(p, abstract=filled[p["id"]]) if p["id"] in filled else p for p in papers]
    historical = [p for p in papers if 0 < (p.get("year") or 0) <= cutoff]
    engine = MiningEngine(historical)
    candidates = set(engine.ids)
    models = load_models()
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
        topic = paper["title"] + " " + (paper.get("abstract") or "")
        methods = run_task(engine, seeds, hidden, models, topic)
        assert all(not set(r["top10"]) & set(seeds) and set(r["top10"]) <= candidates for r in methods.values())
        observations.append(dict(source=paper["id"], year=paper["year"], seeds=seeds, targets=sorted(hidden),
                                 methods=methods))

    summary, paired = summarize_tasks(observations)
    result = dict(cutoff_year=cutoff, corpus_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  historical_papers=len(historical), historical_edges=engine.graph.number_of_edges(),
                  tasks=len(observations), hidden_edges=sum(len(t["targets"]) for t in observations),
                  summary=summary, paired=paired, observations=observations)
    name = "temporal_recovery" if cutoff == 2020 else f"temporal_recovery_{cutoff}"
    if args.with_arxiv:  # paired against the run on the snapshot alone, which must exist
        base = json.loads((ROOT / f"artifacts/{name}.json").read_text())["observations"]
        assert [t["source"] for t in base] == [t["source"] for t in observations]
        name += "_arxiv"
        result["abstracts_filled"] = len(filled)
        result["arxiv_minus_snapshot"] = {}
        for method in observations[0]["methods"]:
            delta = [t["methods"][method]["ndcg"] - b["methods"][method]["ndcg"] for t, b in zip(observations, base)]
            result["arxiv_minus_snapshot"][method] = dict(mean=sum(delta) / len(delta), ci95=bootstrap_mean(delta))
    (ROOT / "artifacts" / f"{name}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "observations"}, indent=2))


if __name__ == "__main__":
    main()
