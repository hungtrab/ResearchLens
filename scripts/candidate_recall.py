"""Share of the hidden papers of each test that the candidate pool of learning to rank holds; a hidden paper outside
the pool can never be ranked.

    uv run python scripts/candidate_recall.py
"""
import json
from pathlib import Path

from researchlens.evaluation import cut_engine
from researchlens.ltr import candidates
from researchlens.mining import MiningEngine

ROOT = Path(__file__).resolve().parents[1]


def recall(engine, observations):
    found = total = 0
    for o in observations:
        pool = set(candidates(engine, o["seeds"])[0])
        found += len(pool & set(o["targets"]))
        total += len(o["targets"])
    return {"hidden": total, "in_pool": found, "recall": found / total}


def main():
    papers = [json.loads(line) for line in (ROOT / "data/papers.jsonl").open() if line.strip()]
    load = lambda name: json.loads((ROOT / "artifacts" / name).read_text())["observations"]  # noqa: E731
    cut = cut_engine(papers, 2020)
    split = ROOT / "artifacts/recommendation_split.jsonl"
    tasks = [json.loads(line) for line in split.open() if line.strip()]
    hidden = {(t["paper_id"], r) for t in tasks for r in t["relevant"]}
    random_engine = MiningEngine([dict(p, references=[r for r in p.get("references", []) if (p["id"], r) not in hidden])
                                  for p in papers])
    result = {"temporal_recovery": recall(cut, load("temporal_recovery.json")),
              "author_next": recall(cut, load("author_next.json")),
              "random_split": recall(random_engine, load("random_split.json"))}
    (ROOT / "artifacts/candidate_recall.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
