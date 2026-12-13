"""Recheck the slide benchmarks on frozen queries and an equal-scale expanded comparison."""
import argparse
import hashlib
import json
import pickle
import time
from collections import Counter
from pathlib import Path

import networkx as nx
import numpy as np
from threadpoolctl import threadpool_limits

from researchlens.corpus import expand_corpus, read_jsonl
from researchlens.evaluation import BASELINES, COMPARISONS, bootstrap_mean, cut_engine, ranking_metrics, run_task, year
from researchlens.evaluation import uniform_random_metrics
from researchlens.ltr import LTRModel, citation_links
from researchlens.mining import MiningEngine
from scripts.evaluate_cold_start import TEST_CUTOFF, TEST_LAST, file_sha256, reference_tasks, snapshot
from scripts.evaluate_llm_ranker import SYSTEM, order_from, prompt
from scripts.evaluate_slm_ranker import SEEDS_SHOWN, describe, graph_evidence, suites
from scripts.train_matched_ltr import without_test_links

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"
DATA = ROOT / "data"
REFERENCE_FILES = {
    "test1": "temporal_recovery.json",
    "test2": "author_next.json",
    "test3": "random_split.json",
    "fresh_2026": "temporal_recovery_fresh_2026.json",
}
POOL = 100


def load(name):
    return json.loads((ARTIFACTS / name).read_text(encoding="utf-8"))


def metrics(order, targets):
    order = order[:10]
    score = ranking_metrics(order, targets)
    return dict(ndcg=score["ndcg_at_10"], recall=score["recall_at_10"],
                hit=float(bool(set(order) & set(targets))))


def recommend(engine, seeds, targets, method, model=None, excluded=None):
    items = engine.recommend(seeds, 10 if excluded is None else 11, method, 0, model)["items"]
    return metrics([item["id"] for item in items if item["id"] != excluded], targets)


def eligible_count(engine, seeds, excluded=None):
    withheld = set(seeds)
    if excluded is not None:
        withheld.add(excluded)
    return len(engine.ids) - len(withheld)


def average(rows):
    return {name: {metric: float(np.mean([row[name][metric] for row in rows])) for metric in rows[0][name]}
            for name in rows[0]}


def compare(rows, pairs):
    result = {}
    for a, b in pairs:
        values = [row[a]["ndcg"] - row[b]["ndcg"] for row in rows]
        result[f"{a}_minus_{b}"] = dict(mean=float(np.mean(values)), ci95=bootstrap_mean(values))
    return result


def warm_latency(engine, seeds, models):
    methods = {"fusion": None, **models}
    times = {name: [] for name in methods}
    for name, model in methods.items():
        engine.recommend(seeds[0], 10, "ltr" if model else name, 0, model)
    for repeat in range(3):
        names = list(methods)
        names = names[repeat:] + names[:repeat]
        for library in seeds:
            for name in names:
                model = methods[name]
                started = time.perf_counter()
                engine.recommend(library, 10, "ltr" if model else name, 0, model)
                times[name].append(1000 * (time.perf_counter() - started))
    return {name: dict(runs=len(values), p50_ms=float(np.percentile(values, 50)),
                       p95_ms=float(np.percentile(values, 95))) for name, values in times.items()}


def fixed_pool(engine, seeds, excluded):
    return [item["id"] for item in engine.recommend(seeds, POOL + 1, "fusion")["items"]
            if item["id"] != excluded][:POOL]


def fixed_pool_metrics(engine, model, seeds, targets, pool):
    ids, scores, _ = model.rank(engine, seeds, pool_ids=pool)
    assert ids == pool
    return metrics([ids[i] for i in np.argsort(-scores, kind="stable")], targets)


def cached_llm(pool, engine, seeds, targets, refs, citers, cache):
    votes = engine.cociting_papers(seeds)
    job = dict(titles=[engine.by_id[s]["title"] for s in sorted(seeds)[:SEEDS_SHOWN]],
               candidates=[describe(engine.by_id[pid], 40) for pid in pool],
               graph=[graph_evidence(pid, seeds, refs, citers, votes) for pid in pool])
    digest = hashlib.sha256((SYSTEM + prompt(job, graph=True)).encode()).hexdigest()
    response = cache.get(digest)
    if response is None:
        return None
    indices, _ = order_from(response["answer"], len(pool))
    return metrics([pool[i] for i in indices], targets)


def load_models(path):
    with path.open("rb") as handle:
        bundle = pickle.load(handle)
    models = {name: LTRModel(saved["model"], tuple(saved["signals"])) for name, saved in bundle["models"].items()}
    return models, bundle


def histories():
    runs = {}
    for name, filename in REFERENCE_FILES.items():
        run = load(filename)
        cutoff = 2020 if name in {"test1", "test2"} else TEST_CUTOFF
        runs[name] = (cutoff, [(row["seeds"], row["targets"], row["source"] if name == "test3" else None)
                               for row in run["observations"]])
    return runs


def matched(papers, path):
    models, bundle = load_models(path)
    archived = LTRModel.load_for_serving(ARTIFACTS / "ltr_model.pkl")
    split = list(read_jsonl(ARTIFACTS / "recommendation_split.jsonl"))
    later = load(REFERENCE_FILES["fresh_2026"])
    slm_model, = load("slm_ranker_pool100.json")["models"].values()
    llm_model = load("llm_ranker_graph_pool100.json")
    cached = {row["prompt_sha256"]: row for row in read_jsonl(ARTIFACTS / "llm_ranker_cache.jsonl")
              if row["model"] == llm_model["model"]}
    slm_observations = iter(slm_model["rows"])
    llm_observations = iter(llm_model["rows"])
    runs = suites(papers, without_test_links(papers, split), split)
    runs.append(("fresh_2026", cut_engine(papers, later["cutoff_year"]),
                 [(row["seeds"], row["targets"], None) for row in later["observations"]]))
    output = {}

    for name, engine, tasks in runs:
        print(f"{name}: {len(tasks)} queries, {len(engine.ids):,} eligible papers before seed exclusions", flush=True)
        rows, pool_rows = [], []
        pool_sizes = Counter()
        replayed = 0
        refs, citers = citation_links(engine)
        for seeds, targets, excluded in tasks:
            row = run_task(engine, seeds, targets, archived, exclude=excluded)
            row = {key: {metric: item[metric] for metric in ("ndcg", "recall", "hit")} for key, item in row.items()}
            row["random"] = uniform_random_metrics(eligible_count(engine, seeds, excluded), len(targets))
            row["coupling"] = recommend(engine, seeds, targets, "coupling", excluded=excluded)
            row["ltr_refit"] = recommend(engine, seeds, targets, "ltr", models["ltr"], excluded)
            row["ltr_coupling"] = recommend(engine, seeds, targets, "ltr", models["ltr_coupling"], excluded)
            rows.append(row)
            if name == "fresh_2026":
                continue
            pool = fixed_pool(engine, seeds, excluded)
            pool_sizes[len(pool)] += 1
            pool_row = {"random": uniform_random_metrics(len(pool), len(targets), len(set(pool).intersection(targets))),
                        "fusion": metrics(pool, targets),
                        "ltr": fixed_pool_metrics(engine, models["ltr"], seeds, targets, pool),
                        "ltr_coupling": fixed_pool_metrics(engine, models["ltr_coupling"], seeds, targets, pool)}
            slm, llm = next(slm_observations), next(llm_observations)
            assert name == slm["suite"] == llm["suite"]
            # Stored per-query SLM scores are fair to reuse only for the original candidate inputs.
            if not np.isclose(pool_row["fusion"]["ndcg"], slm["fusion"], atol=1e-12):
                raise RuntimeError(f"Rank Fusion changed in {name}; the stored SLM inputs cannot be replayed")
            pool_row["slm_archived"] = dict(ndcg=slm["slm"], hit=slm["slm_hit"])
            replay = cached_llm(pool, engine, seeds, targets, refs, citers, cached)
            if replay is None:
                raise RuntimeError(f"Missing exact cached LLM prompt in {name}; candidate inputs cannot be verified")
            replayed += 1
            assert np.isclose(replay["ndcg"], llm["llm"], atol=1e-12)
            pool_row["llm_cached"] = replay
            pool_rows.append(pool_row)

        reference = load(REFERENCE_FILES[name])
        means = average(rows)
        output[name] = dict(papers=len(engine.ids), edges=engine.graph.number_of_edges(), queries=len(tasks),
                            targets=sum(len(targets) for _, targets, _ in tasks), summary=means,
                            slide_ndcg={method: reference["summary"][method]["ndcg"] for method in (*BASELINES, "ltr")},
                            paired=compare(rows, (*COMPARISONS, ("ltr_coupling", "ltr_refit"),
                                                  ("ltr_coupling", "ltr"), ("ltr_coupling", "walk"),
                                                  ("ltr_coupling", "fusion"), ("ltr_coupling", "random"))))
        if pool_rows:
            output[name]["fixed_pool"] = dict(size_counts=dict(pool_sizes), llm_replayed=replayed,
                                              summary=average(pool_rows),
                                              paired=compare(pool_rows, (("ltr_coupling", "ltr"),
                                                                         ("ltr_coupling", "random"),
                                                                         ("slm_archived", "ltr_coupling"),
                                                                         ("llm_cached", "ltr_coupling"))))
    return dict(training=bundle["tasks_by_cutoff"], last_training_label_year=bundle["last_label_year"],
                language_model_timings=dict(slm_archived=slm_model["seconds_per_request"],
                                            llm_archived=llm_model["seconds_per_request"]),
                latency=warm_latency(MiningEngine(papers), [seeds for seeds, _, _ in runs[0][2][:50]],
                                     dict(ltr_archived=archived, ltr_refit=models["ltr"],
                                          ltr_coupling=models["ltr_coupling"])),
                benchmarks=output)


def expansion_coverage(papers, tasks):
    original_ids = {paper["id"] for paper in papers}
    new_targets = [targets - original_ids for _, _, targets in tasks]
    return dict(queries_with_new_seeds=sum(bool(set(seeds) - original_ids) for _, seeds, _ in tasks),
                queries_with_new_targets=sum(map(bool, new_targets)),
                new_hidden_citations=sum(map(len, new_targets)),
                total_hidden_citations=sum(len(targets) for _, _, targets in tasks))


def expanded(papers):
    previous = load("cold_start_results.json")
    for filename, digest in previous["inputs"].items():
        assert file_sha256(DATA / filename) == digest, f"Expanded snapshot changed: {filename}"
    engine, aliases = snapshot(papers, DATA / "conferences/papers.jsonl", TEST_CUTOFF)
    tasks = list(reference_tasks(engine, aliases, read_jsonl(DATA / "fresh_2026.jsonl"), TEST_CUTOFF, TEST_LAST,
                                 previous["testing"]["queries"]))
    assert [pid for pid, _, _ in tasks] == [row["source"] for row in previous["observations"]]
    print(f"Expanded test: {len(tasks)} queries over {len(engine.ids):,} papers", flush=True)
    rows = []
    by_citations = {}
    for index, ((_, seeds, targets), saved) in enumerate(zip(tasks, previous["observations"]), start=1):
        row = {method: recommend(engine, seeds, targets, method) for method in (*BASELINES, "coupling")}
        count = eligible_count(engine, seeds)
        row["random"] = uniform_random_metrics(count, len(targets))
        for method in ("ltr", "ltr_coupling"):
            row[method] = {metric: saved["cohorts"]["all"][method][metric] for metric in ("ndcg", "recall", "hit")}
        for label, values in saved["cohorts"].items():
            random_score = uniform_random_metrics(count, values["ltr"]["targets"])
            by_citations.setdefault(label, []).append(dict(random=random_score, ltr_coupling=values["ltr_coupling"]))
        rows.append(row)
        if index % 100 == 0:
            print(f"Expanded test: {index}/{len(tasks)}", flush=True)
    return dict(papers=len(engine.ids), queries=len(tasks), cutoff=TEST_CUTOFF,
                coverage=expansion_coverage(papers, tasks), summary=average(rows),
                random_by_citations={label: dict(expected=average(values)["random"],
                                                paired=compare(values, (("ltr_coupling", "random"),)))
                                     for label, values in by_citations.items()},
                paired=compare(rows, (("walk", "cocitation"), ("fusion", "hybrid"),
                                      ("ltr_coupling", "ltr"), ("ltr_coupling", "walk"),
                                      ("ltr_coupling", "fusion"), ("ltr_coupling", "random"))))


def transfer(papers, path):
    """Replay the original labels after increasing the candidate corpus at each temporal cutoff."""
    models, bundle = load_models(path)
    split = list(read_jsonl(ARTIFACTS / "recommendation_split.jsonl"))
    output = {}
    engine, previous_cutoff = None, None
    catalog = DATA / "conferences/papers.jsonl"
    for name, (cutoff, tasks) in histories().items():
        if cutoff != previous_cutoff or name == "fresh_2026":
            engine = None
            workspace, _ = expand_corpus([p for p in papers if 0 < year(p) <= cutoff],
                                         (p for p in read_jsonl(catalog) if 0 < year(p) <= cutoff))
            if name == "test3":
                workspace = without_test_links(workspace, split)
            engine = MiningEngine(workspace)
            previous_cutoff = cutoff
        print(f"{name} expanded: {len(tasks)} queries over {len(engine.ids):,} papers", flush=True)
        rows = []
        for index, (seeds, targets, excluded) in enumerate(tasks, start=1):
            assert set(seeds + targets).issubset(engine.pos)
            row = {method: recommend(engine, seeds, targets, method, excluded=excluded)
                   for method in (*BASELINES, "coupling")}
            row["random"] = uniform_random_metrics(eligible_count(engine, seeds, excluded), len(targets))
            for method, model in models.items():
                row[method] = recommend(engine, seeds, targets, "ltr", model, excluded)
            rows.append(row)
            if index % 100 == 0:
                print(f"{name} expanded: {index}/{len(tasks)}", flush=True)
        output[name] = dict(papers=len(engine.ids), cutoff=cutoff, edges=engine.graph.number_of_edges(),
                            queries=len(tasks), targets=sum(len(targets) for _, targets, _ in tasks),
                            summary=average(rows),
                            paired=compare(rows, (*COMPARISONS, ("ltr_coupling", "ltr"),
                                                  ("ltr_coupling", "walk"), ("ltr_coupling", "fusion"),
                                                  ("ltr_coupling", "random"))))
    return dict(training=bundle["tasks_by_cutoff"], benchmarks=output)


def describe_corpus(engine):
    references = 0
    with_references = 0
    for paper in engine.papers:
        unique = set(paper.get("references", ())) - {paper["id"]}
        references += len(unique)
        with_references += bool(unique)
    edges = engine.graph.number_of_edges()
    components = [len(component) for component in nx.weakly_connected_components(engine.graph)]
    return dict(papers=len(engine.ids), internal_edges=edges, references=references,
                external_references=references - edges, papers_with_references=with_references,
                papers_with_internal_references=int((engine.outgoing > 0).sum()),
                papers_without_incoming=int((engine.incoming == 0).sum()),
                papers_with_abstract=sum(bool(p.get("abstract")) for p in engine.papers),
                isolates=int(((engine.incoming == 0) & (engine.outgoing == 0)).sum()),
                weak_components=len(components), largest_weak_component=max(components),
                louvain_communities=len(set(engine.communities.values())),
                by_year=dict(sorted(Counter(year(p) for p in engine.papers).items())),
                edges_per_paper=edges / len(engine.ids))


def corpus_statistics(papers):
    original = describe_corpus(cut_engine(papers, TEST_CUTOFF))
    engine, aliases = snapshot(papers, DATA / "conferences/papers.jsonl", TEST_CUTOFF)
    return dict(cutoff=TEST_CUTOFF, original=original, expanded=describe_corpus(engine),
                remapped_ids=len(aliases))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("matched", "expanded", "transfer", "stats"))
    parser.add_argument("--model", type=Path, help="bundle written by scripts.train_matched_ltr")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.phase in {"matched", "transfer"} and args.model is None:
        parser.error("--model is required for the matched and transfer phases")
    papers = list(read_jsonl(DATA / "papers.jsonl"))
    with threadpool_limits(limits=1):
        if args.phase == "matched":
            result = matched(papers, args.model)
        elif args.phase == "transfer":
            result = transfer(papers, args.model)
        elif args.phase == "expanded":
            result = expanded(papers)
        else:
            result = corpus_statistics(papers)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
