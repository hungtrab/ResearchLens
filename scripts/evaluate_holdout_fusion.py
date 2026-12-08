"""Test 3, random split: the frozen split hides random citation links of 120 papers. The graph keeps every other
link. Each paper's remaining references are the library, and the hidden ones are the targets. The paper itself never
counts as a suggestion."""
import json
from pathlib import Path

from researchlens.evaluation import engine_with_vectors, run_task, summarize_tasks
from scripts.evaluate_temporal import load_ltr

ROOT = Path(__file__).resolve().parents[1]


def main():
    papers = [json.loads(line) for line in (ROOT / "data/papers.jsonl").open() if line.strip()]
    tasks = [json.loads(line) for line in (ROOT / "artifacts/recommendation_split.jsonl").open() if line.strip()]
    hidden = {(t["paper_id"], r) for t in tasks for r in t["relevant"]}
    train = engine_with_vectors([dict(p, references=[r for r in p.get("references", []) if (p["id"], r) not in hidden])
                                 for p in papers])
    ltr = load_ltr()

    observations = []
    for task in tasks:
        methods = run_task(train, task["seeds"], task["relevant"], ltr, exclude=task["paper_id"])
        observations.append(dict(source=task["paper_id"], seeds=task["seeds"], targets=task["relevant"],
                                 methods=methods))

    summary, paired = summarize_tasks(observations)
    result = dict(tasks=len(observations), hidden_links=len(hidden), summary=summary, paired=paired,
                  observations=observations)
    (ROOT / "artifacts/holdout_fusion.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "observations"}, indent=2))


if __name__ == "__main__":
    main()
