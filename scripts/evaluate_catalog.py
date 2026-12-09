"""Coverage of the conference catalog and the speed of its full text search, written to catalog_results.json.
The catalog has no relevance labels, so this measures only how fast a search returns.

    uv run python scripts/evaluate_catalog.py
"""
import hashlib
import json
import os
import platform
import sqlite3
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from researchlens.catalog import CONFERENCES, Catalog

ROOT = Path(__file__).resolve().parents[1]
QUERIES = ["graph neural networks", "large language models", "information retrieval", "diffusion models",
           "reinforcement learning", "machine translation", "object detection", "semantic segmentation",
           "speech recognition", "causal inference", "federated learning", "domain adaptation", "question answering",
           "contrastive learning", "adversarial robustness", "knowledge graphs", "image generation",
           "vision transformers", "sentiment analysis", "recommendation systems"]
PROTOCOL = ("Single process, fresh disk index, 20 fixed topical queries warmed once then five rounds; alternate "
            "unfiltered and conference-filtered rounds. Full search includes count, BM25 ranking and top20 JSON "
            "decoding. Excludes HTTP/browser/network and startup. Descriptive coverage/latency only; no relevance "
            "labels for this expanded corpus.")


def main():
    source = ROOT / "data/conferences/papers.jsonl"
    manifest = json.loads(source.with_name("manifest.json").read_text())
    sha = hashlib.sha256(source.read_bytes()).hexdigest()
    assert sha == manifest["sha256"]
    with tempfile.TemporaryDirectory(prefix="researchlens-catalog-eval-") as tmp:
        catalog = Catalog(Path(tmp) / "catalog.sqlite")
        start = time.perf_counter()
        catalog.sync(source)
        build_seconds = time.perf_counter() - start
        stats = catalog.stats()
        assert stats["papers"] == manifest["papers"]
        for query in QUERIES:  # one warm up round
            catalog.search(query)
        measurements, load = [], [os.getloadavg()[0]]  # the load average before and after, to judge the timings
        for repeat in range(5):
            for i, query in enumerate(QUERIES):
                conference = CONFERENCES[i % len(CONFERENCES)] if repeat % 2 else None
                start = time.perf_counter()
                result = catalog.search(query, conference=conference, limit=20)
                measurements.append(dict(query=query, conference=conference, repeat=repeat,
                                         elapsed_ms=1000 * (time.perf_counter() - start), total=result["total"]))
        load.append(os.getloadavg()[0])
        index_bytes = catalog.path.stat().st_size
    latency = [m["elapsed_ms"] for m in measurements]
    result = dict(generated_at=datetime.now(timezone.utc).isoformat(), source_sha256=sha, papers=stats["papers"],
                  coverage=manifest["coverage"], abstracts=sum(x["abstracts"] for x in stats["coverage"]),
                  index_build_s=build_seconds, index_bytes=index_bytes, source_bytes=source.stat().st_size,
                  latency=dict(queries=len(measurements), p50_ms=float(np.percentile(latency, 50)),
                               p95_ms=float(np.percentile(latency, 95)), max_ms=max(latency),
                               load_average_1min=load),
                  measurements=measurements,
                  environment=dict(python=platform.python_version(), sqlite=sqlite3.sqlite_version,
                                   platform=platform.platform(), cpu=platform.machine()),
                  protocol=PROTOCOL)
    (ROOT / "artifacts/catalog_results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k not in ("measurements", "coverage")}, indent=2))


if __name__ == "__main__":
    main()
