"""Test 3 keeps the papers that are newer than the hidden links. How much of cocitation's score comes from
witnesses a reader could not have seen, because they appeared after the paper whose links were hidden?
Run: uv run python scripts/check_future_witnesses.py  (writes artifacts/future_witnesses.json)"""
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
        witnesses = train.co_citation_witnesses(task["seeds"])
        for pid in task["relevant"]:
            if pid in witnesses:
                found += 1
                newer_only += all(year[w["paper_id"]] > source_year for w in witnesses[pid])
        past = {c: [w for w in ev if year[w["paper_id"]] <= source_year] for c, ev in witnesses.items()}
        past = {c: ev for c, ev in past.items() if ev and c != task["paper_id"]}
        ranked = sorted(past, key=lambda c: (-len(past[c]), c))[:10]
        scores.append(ranking_metrics(ranked, set(task["relevant"]))["ndcg_at_10"])
    result = dict(hidden_with_witness=found, only_newer_witnesses=newer_only,
                  cocitation_ndcg_past_witnesses=float(np.mean(scores)))
    (ROOT / "artifacts/future_witnesses.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
