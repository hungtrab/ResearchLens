"""Test 2 (E2b), next reading: what does an author read next? The library is the author's papers up to the cut year
and their references. The targets are the papers the author cites for the first time after the cut. The graph stops
at the cut year. The topic of the decision model that reads one is the titles of the author's later papers."""
import ast
import hashlib
import json
from pathlib import Path

import numpy as np

from researchlens.evaluation import run_task, summarize_tasks
from researchlens.mining import MiningEngine
from scripts.evaluate_temporal import load_models

ROOT = Path(__file__).resolve().parents[1]
CUTOFF = 2020
MIN_LIBRARY = 3


def year(paper):
    return int(paper.get("year") or 0)


def authors(paper):
    value = paper.get("authors") or []
    return ast.literal_eval(value) if isinstance(value, str) else value


def main():
    path = ROOT / "data/papers.jsonl"
    with path.open() as source:
        papers = [json.loads(line) for line in source if line.strip()]
    historical = [p for p in papers if 0 < year(p) <= CUTOFF]
    engine = MiningEngine(historical)
    candidates = set(engine.ids)
    models = load_models()

    by_author = {}
    for paper in papers:
        for name in authors(paper):
            by_author.setdefault(name, []).append(paper)

    observations = []
    for name, written in sorted(by_author.items()):
        before = [p for p in written if 0 < year(p) <= CUTOFF]
        after = [p for p in written if year(p) > CUTOFF]
        if not before or not after:
            continue
        own = {p["id"] for p in written}
        library = {p["id"] for p in before} | {r for p in before for r in p.get("references", [])}
        library &= candidates
        new_reads = {r for p in after for r in p.get("references", [])} & candidates
        targets = new_reads - library - own
        if len(library) < MIN_LIBRARY or not targets:
            continue
        seeds = sorted(library)
        topic = " ".join(p["title"] for p in after)
        observations.append(dict(author=name, seeds=seeds, targets=sorted(targets),
                                 methods=run_task(engine, seeds, targets, models, topic)))

    summary, paired = summarize_tasks(observations)
    result = dict(cutoff_year=CUTOFF, corpus_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  authors=len(observations), targets=sum(len(t["targets"]) for t in observations),
                  median_library=float(np.median([len(t["seeds"]) for t in observations])),
                  summary=summary, paired=paired, observations=observations)
    (ROOT / "artifacts/author_next.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    print(json.dumps({k: v for k, v in result.items() if k != "observations"}, indent=2))


if __name__ == "__main__":
    main()
