"""Train the expanded LTR and measure retrieval and ranking by historical incoming citation count."""
import argparse
import hashlib
import json
import pickle
import random
import time
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from researchlens.corpus import expand_corpus, read_jsonl
from researchlens.evaluation import bootstrap_mean, ranking_metrics, year
from researchlens.ltr import COUPLING_SIGNALS, SIGNALS, LTRModel, candidates, with_ranks
from researchlens.mining import MiningEngine
from scripts.train_ltr import APP_LEARNER, learner

ROOT = Path(__file__).resolve().parents[1]
TRAIN_CUTOFF = 2022
TRAIN_LAST = 2024
TEST_CUTOFF = 2025
TEST_LAST = 2026
COHORTS = ("all", "0", "1–5", ">5")
METHODS = ("ltr", "ltr_coupling")


def snapshot(base, catalog, cutoff):
    papers, aliases = expand_corpus([p for p in base if 0 < year(p) <= cutoff],
                                    (p for p in read_jsonl(catalog) if 0 < year(p) <= cutoff))
    return MiningEngine(papers), aliases


def reference_tasks(engine, aliases, later, cutoff, last, limit):
    """Split a later citing paper's known historical references into saved and hidden papers."""
    by_source = {}
    for paper in later:
        pid = aliases.get(paper["id"], paper["id"])
        if not cutoff < year(paper) <= last or pid in engine.pos:
            continue
        refs = (aliases.get(ref, ref) for ref in paper.get("references", []))
        by_source.setdefault(pid, set()).update(ref for ref in refs if ref in engine.pos)
    sources = sorted(pid for pid, refs in by_source.items() if len(refs) >= 6)
    random.Random(42).shuffle(sources)
    for pid in sources[:limit]:
        refs = sorted(by_source[pid])
        hidden = set(random.Random(f"42:{pid}").sample(refs, len(refs) // 3))
        yield pid, sorted(by_source[pid] - hidden), hidden


def grouped_metrics(engine, methods, targets):
    """Score the same top ten against each cohort's hidden citations without reranking."""
    groups = {label: set() for label in COHORTS[1:]}
    for target in targets:
        count = engine.graph.in_degree(target)
        label = "0" if count == 0 else "1–5" if count <= 5 else ">5"
        groups[label].add(target)
    groups["all"] = targets
    result = {}
    for label, relevant in groups.items():
        if not relevant:
            continue
        result[label] = {}
        for method, (top10, pool) in methods.items():
            score = ranking_metrics(top10, relevant)
            result[label][method] = dict(targets=len(relevant), ndcg=score["ndcg_at_10"],
                                        recall=score["recall_at_10"], hit=float(bool(relevant.intersection(top10))),
                                        candidate_recall=len(relevant.intersection(pool)) / len(relevant))
    return result


def train(engine, tasks):
    features = {method: [] for method in METHODS}
    labels = {method: [] for method in METHODS}
    for _, seeds, targets in tasks:
        base_scores = engine.base_scores(seeds)
        for method in METHODS:
            ids, x = candidates(engine, seeds, base_scores, coupling=method == "ltr_coupling")
            features[method].append(with_ranks(x))
            labels[method].extend(pid in targets for pid in ids)
    models = {}
    for method, signals in zip(METHODS, (SIGNALS, COUPLING_SIGNALS)):
        if not any(labels[method]) or all(labels[method]):
            raise ValueError(f"Training tasks must supply both positive and negative candidates for {method}")
        models[method] = LTRModel(learner(APP_LEARNER).fit(np.vstack(features[method]), labels[method]), signals)
    return models


def evaluate(engine, tasks, models):
    observations = []
    for pid, seeds, targets in tasks:
        base_scores = engine.base_scores(seeds)
        methods = {}
        for method, model in models.items():
            ids, scores, _ = model.rank(engine, seeds, base_scores)
            top10 = [ids[i] for i in np.argsort(-scores, kind="stable")[:10]]
            methods[method] = (top10, set(ids))
        observations.append(dict(source=pid, cohorts=grouped_metrics(engine, methods, targets)))
    return observations


def summarize(observations):
    summary = {}
    for label in COHORTS:
        tasks = [row["cohorts"][label] for row in observations if label in row["cohorts"]]
        entry = dict(queries=len(tasks), hidden_citations=sum(row["ltr"]["targets"] for row in tasks))
        if tasks:
            for method in METHODS:
                entry[method] = {metric: float(np.mean([row[method][metric] for row in tasks]))
                                 for metric in ("ndcg", "recall", "hit", "candidate_recall")}
            delta = [row["ltr_coupling"]["ndcg"] - row["ltr"]["ndcg"] for row in tasks]
            entry["ndcg_delta"] = dict(mean=float(np.mean(delta)), ci95=bootstrap_mean(delta))
        summary[label] = entry
    return summary


def file_sha256(path):
    """Hash JSONL with LF endings, independently of Git's checkout newline settings."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for line in handle:
            digest.update(line[:-2] + b"\n" if line.endswith(b"\r\n") else line)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-tasks", type=int, default=320)
    parser.add_argument("--test-tasks", type=int, default=500)
    parser.add_argument("--data", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, default=ROOT / "artifacts")
    args = parser.parse_args()
    if min(args.train_tasks, args.test_tasks) < 1:
        parser.error("Task limits must be positive.")
    papers = args.data / "papers.jsonl"
    catalog = args.data / "conferences/papers.jsonl"
    fresh = args.data / "fresh_2026.jsonl"
    base = list(read_jsonl(papers))
    with threadpool_limits(limits=1):
        engine, aliases = snapshot(base, catalog, TRAIN_CUTOFF)
        tasks = list(reference_tasks(engine, aliases, read_jsonl(catalog), TRAIN_CUTOFF, TRAIN_LAST, args.train_tasks))
        print(f"Training on {len(tasks)} queries over {len(engine.ids):,} papers", flush=True)
        models = train(engine, tasks)
        training = dict(cutoff=TRAIN_CUTOFF, last=TRAIN_LAST, queries=len(tasks), papers=len(engine.ids))
        del engine

        start = time.perf_counter()
        engine, aliases = snapshot(base, catalog, TEST_CUTOFF)
        tasks = list(reference_tasks(engine, aliases, read_jsonl(fresh), TEST_CUTOFF, TEST_LAST, args.test_tasks))
        if not tasks:
            raise ValueError("No evaluation query has enough historical references.")
        print(f"Testing {len(tasks)} queries over {len(engine.ids):,} papers", flush=True)
        observations = evaluate(engine, tasks, models)
    benchmark = dict(
        inputs={path.relative_to(args.data).as_posix(): file_sha256(path)
                for path in (papers, catalog, fresh)},
        citation_count="Incoming links within the graph at the test cutoff",
        training=training,
        testing=dict(cutoff=TEST_CUTOFF, last=TEST_LAST, papers=len(engine.ids),
                     edges=engine.graph.number_of_edges(), queries=len(tasks),
                     seconds=round(time.perf_counter() - start, 2)),
        summary=summarize(observations),
        observations=observations,
    )
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "cold_start_results.json").write_text(json.dumps(benchmark, indent=2) + "\n", encoding="utf-8")
    model = models["ltr_coupling"]
    with (args.output / "ltr_coupling.pkl").open("wb") as handle:
        pickle.dump(dict(model=model.model, signals=model.signals), handle)
    print(json.dumps(benchmark["summary"], indent=2))


if __name__ == "__main__":
    main()
