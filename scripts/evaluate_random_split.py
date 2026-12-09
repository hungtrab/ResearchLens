"""Test 3, random split: hide a third of the references of 120 random papers that have at least six references in
the corpus. The graph keeps every other link, newer papers included. A paper's remaining references are the library
and the hidden ones the targets; the paper itself never counts as a suggestion. The split is drawn once with seed 42
and frozen in artifacts/recommendation_split.jsonl, because the walk choice and the learning to rank training leave
its links out.

The test also measures the diversity slider of the app: the top ten of the walk and of learning to rank with MMR at
two weights, by nDCG@10, by diversity (one minus the mean TF-IDF cosine between the ten papers) and by the share of
the corpus that appears in at least one top ten. Last, it compares the tasks whose paper is from 2020 or before with
the newer ones, to see where the walk and learning to rank lose to cocitation.

Run: uv run python -m scripts.evaluate_random_split"""
import hashlib
import json
from pathlib import Path

import numpy as np

from researchlens.evaluation import bootstrap_mean, ranking_metrics, run_task, summarize_tasks
from researchlens.mining import MiningEngine
from scripts.evaluate_temporal import load_ltr

ROOT = Path(__file__).resolve().parents[1]
SPLIT = ROOT / "artifacts/recommendation_split.jsonl"
TASKS = 120
WEIGHTS = (0, 0.15, 0.3)


def draw_split(engine, n_tasks=TASKS):
    """A third of the references of random papers with at least six, chosen with seed 42."""
    rng = np.random.default_rng(42)
    eligible = sorted(p for p in engine.ids if engine.graph.out_degree(p) >= 6)
    tasks = []
    for pid in sorted(rng.choice(eligible, size=min(n_tasks, len(eligible)), replace=False).tolist()):
        refs = sorted(engine.graph.successors(pid))
        hidden = set(rng.choice(refs, size=max(1, len(refs) // 3), replace=False).tolist())
        tasks.append({"paper_id": pid, "seeds": [r for r in refs if r not in hidden], "relevant": sorted(hidden)})
    return tasks


def diversity(engine, tasks, ltr):
    """nDCG@10, diversity and corpus coverage of the walk and learning to rank at each MMR weight, and the paired
    change in nDCG@10 from the same method without MMR."""
    rows = []
    for method in ("walk", "ltr"):
        for weight in WEIGHTS:
            ndcg, spread, seen = [], [], set()
            for task in tasks:
                items = engine.recommend(task["seeds"], 11, method, weight, ltr)["items"]
                top = [item["id"] for item in items if item["id"] != task["paper_id"]][:10]
                at = [engine.pos[pid] for pid in top]
                if len(at) > 1:
                    cosine = (engine.tfidf[at] @ engine.tfidf[at].T).toarray()[np.triu_indices(len(at), 1)]
                    spread.append(1 - float(cosine.mean()))
                ndcg.append(ranking_metrics(top, task["relevant"])["ndcg_at_10"])
                seen.update(top)
            rows.append(dict(method=method, weight=weight, ndcg=float(np.mean(ndcg)), diversity=float(np.mean(spread)),
                             coverage=len(seen) / len(engine.ids), per_task=ndcg))
    for row in rows:
        base = next(r for r in rows if r["method"] == row["method"] and r["weight"] == 0)
        delta = np.subtract(row["per_task"], base["per_task"])
        row["minus_no_mmr"] = dict(mean=float(delta.mean()), ci95=bootstrap_mean(delta))
    return [{k: v for k, v in row.items() if k != "per_task"} for row in rows]


def by_period(papers, observations, last=2020):
    """nDCG@10 of cocitation, the walk and learning to rank on the tasks whose paper is from 2020 or before and on the
    newer ones, with the paired differences from cocitation."""
    year = {p["id"]: p["year"] for p in papers}
    out = {}
    for name, keep in (("up_to_2020", lambda y: y <= last), ("after_2020", lambda y: y > last)):
        part = [o for o in observations if keep(year[o["source"]])]
        ndcg = {m: np.array([o["methods"][m]["ndcg"] for o in part]) for m in ("cocitation", "walk", "ltr")}
        out[name] = dict(tasks=len(part), ndcg={m: float(v.mean()) for m, v in ndcg.items()})
        for m in ("walk", "ltr"):
            gain = ndcg[m] - ndcg["cocitation"]
            out[name][f"{m}_minus_cocitation"] = dict(mean=float(gain.mean()), ci95=bootstrap_mean(gain))
    return out


def main():
    papers = [json.loads(line) for line in (ROOT / "data/papers.jsonl").open() if line.strip()]
    if not SPLIT.exists():
        SPLIT.write_text("".join(json.dumps(t) + "\n" for t in draw_split(MiningEngine(papers))))
    tasks = [json.loads(line) for line in SPLIT.open() if line.strip()]
    hidden = {(t["paper_id"], r) for t in tasks for r in t["relevant"]}
    engine = MiningEngine([dict(p, references=[r for r in p.get("references", []) if (p["id"], r) not in hidden])
                           for p in papers])
    ltr = load_ltr()

    observations = [dict(source=t["paper_id"], seeds=t["seeds"], targets=t["relevant"],
                         methods=run_task(engine, t["seeds"], t["relevant"], ltr, exclude=t["paper_id"]))
                    for t in tasks]
    summary, paired = summarize_tasks(observations)
    result = dict(tasks=len(tasks), hidden_links=len(hidden), split_sha256=hashlib.sha256(SPLIT.read_bytes()).hexdigest(),
                  summary=summary, paired=paired, diversity=diversity(engine, tasks, ltr),
                  by_period=by_period(papers, observations), observations=observations)
    (ROOT / "artifacts/random_split.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "observations"}, indent=2))


if __name__ == "__main__":
    main()
