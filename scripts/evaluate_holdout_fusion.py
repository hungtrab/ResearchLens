"""Test 3 (E3), random links: the frozen split hides random citation links of 120 papers. The graph keeps every
other link. Each paper's remaining references are the library, and the hidden ones are the targets. The paper
itself never counts as a suggestion. The topic of the decision model that reads one is the paper's title and
abstract."""
import json
from pathlib import Path

from researchlens.evaluation import run_task, summarize_tasks
from researchlens.mining import MiningEngine
from scripts.evaluate_temporal import load_models

ROOT = Path(__file__).resolve().parents[1]


def main():
    papers = [json.loads(line) for line in (ROOT / "data/papers.jsonl").open() if line.strip()]
    by_id = {p["id"]: p for p in papers}
    tasks = [json.loads(line) for line in (ROOT / "artifacts/recommendation_split.jsonl").open() if line.strip()]
    hidden = {(t["paper_id"], r) for t in tasks for r in t["relevant"]}
    train = MiningEngine([dict(p, references=[r for r in p.get("references", []) if (p["id"], r) not in hidden])
                          for p in papers])
    models = load_models()

    observations = []
    for task in tasks:
        paper = by_id[task["paper_id"]]
        topic = paper["title"] + " " + (paper.get("abstract") or "")
        methods = run_task(train, task["seeds"], task["relevant"], models, topic, exclude=task["paper_id"])
        observations.append(dict(source=task["paper_id"], seeds=task["seeds"], targets=task["relevant"],
                                 methods=methods))

    summary, paired = summarize_tasks(observations)
    result = dict(tasks=len(observations), hidden_links=len(hidden), summary=summary, paired=paired,
                  observations=observations)
    (ROOT / "artifacts/holdout_fusion.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "observations"}, indent=2))


if __name__ == "__main__":
    main()
