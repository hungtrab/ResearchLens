"""Warm in-process latency of each recommender on the full corpus, the way the API calls it.

Saved papers are the seed sets of the first 50 tasks of Test 1. Each set runs three times after one warm up;
limit 10, no MMR, as on the Library page. Excludes HTTP and the browser.
Run: uv run python -m scripts.benchmark_recommend"""
import json
import os
import platform
import time
from pathlib import Path

import numpy as np

from researchlens.evaluation import engine_with_vectors
from researchlens.ltr import LTRModel
from researchlens.mining import RECOMMEND_METHODS

ROOT = Path(__file__).resolve().parents[1]
SETS, REPEATS = 50, 3


def main():
    papers = [json.loads(line) for line in (ROOT / "data/papers.jsonl").read_text().splitlines() if line.strip()]
    engine = engine_with_vectors(papers)
    ltr = LTRModel.load(ROOT / "artifacts/ltr_model.pkl")
    tasks = json.loads((ROOT / "artifacts/temporal_recovery.json").read_text())["observations"][:SETS]
    summary = {}
    for method in RECOMMEND_METHODS:
        engine.recommend(tasks[0]["seeds"], 10, method, 0, ltr)
        times = []
        for _ in range(REPEATS):
            for task in tasks:
                started = time.perf_counter()
                engine.recommend(task["seeds"], 10, method, 0, ltr)
                times.append(1000 * (time.perf_counter() - started))
        summary[method] = dict(runs=len(times), p50_ms=float(np.percentile(times, 50)),
                               p95_ms=float(np.percentile(times, 95)))
        print(method, {k: round(v, 1) for k, v in summary[method].items()}, flush=True)
    (ROOT / "artifacts/latency_recommend.json").write_text(json.dumps(dict(
        scope="warm in-process engine.recommend, limit 10, no MMR; excludes HTTP and browser",
        machine=platform.processor() or platform.machine(), load_average_1min=os.getloadavg()[0], papers=len(papers),
        summary=summary), indent=2))


if __name__ == "__main__":
    main()
