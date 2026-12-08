"""Test 3 keeps the papers that are newer than the hidden links. How much of cocitation's score comes from
cociting papers a reader could not have seen, because they appeared after the paper whose links were hidden?
Run: uv run python -m scripts.check_future_cociting  (writes artifacts/future_cociting.json)"""
import json
from pathlib import Path

import numpy as np

from researchlens.evaluation import ranking_metrics
from researchlens.mining import MiningEngine

ROOT = Path(__file__).resolve().parents[1]


def main():
    papers = [json.loads(line) for line in (ROOT / "data/papers.jsonl").open() if line.strip()]
    year = {p["id"]: p.get("year") or 0 for p in papers}
    tasks = [json.loads(line) for line in (ROOT / "artifacts/recommendation_split.jsonl").open() if line.strip()]
    hidden = {(t["paper_id"], r) for t in tasks for r in t["relevant"]}
    train = MiningEngine([dict(p, references=[r for r in p.get("references", []) if (p["id"], r) not in hidden])
                          for p in papers])
    found = newer_only = 0
    scores = []
    for task in tasks:
        source_year = year[task["paper_id"]]
        cociting = train.cociting_papers(task["seeds"])
        for pid in task["relevant"]:
            if pid in cociting:
                found += 1
                newer_only += all(year[c["paper_id"]] > source_year for c in cociting[pid])
        past = {pid: [c for c in found_by if year[c["paper_id"]] <= source_year] for pid, found_by in cociting.items()}
        past = {pid: found_by for pid, found_by in past.items() if found_by and pid != task["paper_id"]}
        ranked = sorted(past, key=lambda pid: (-len(past[pid]), pid))[:10]
        scores.append(ranking_metrics(ranked, set(task["relevant"]))["ndcg_at_10"])
    result = dict(hidden_links_found=found, found_only_by_newer_papers=newer_only,
                  cocitation_ndcg_with_older_papers_only=float(np.mean(scores)))
    (ROOT / "artifacts/future_cociting.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
