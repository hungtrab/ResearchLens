"""Test 4: a question asked before any paper is saved, answered by search and, optionally, the citation graph.

The tasks come from hidden citations, as in Test 1. Each paper published after the cut year whose references include
at least six papers up to that year gives one task: its title is the question, and all those references are the
papers to find. Papers after the cut year are not candidates. The cut year 2018, with the papers of 2019 and 2020,
chooses among 30 settings: three searches alone, or each followed by one of three recommenders that start from its
5, 10 or 20 best hits. The cut year 2020, which gives the same 219 papers as Test 1, is scored once. The search with
BM25 and PageRank, the default of the search box before embeddings, is scored as a reference.
    uv run python -m scripts.evaluate_rag
"""
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from researchlens.embedding import document_vectors
from researchlens.evaluation import bootstrap_mean, ranking_metrics
from researchlens.mining import MiningEngine
from researchlens.rag import retrieve

ROOT = Path(__file__).resolve().parents[1]
VALIDATION, TEST = 2018, 2020
SEARCHES = ("bm25", "embedding", "bm25_embedding")
SETTINGS = [*SEARCHES, *(f"{search}+{expander}@{seeds}" for search in SEARCHES
                         for expander in ("graph", "cocitation", "fusion") for seeds in (5, 10, 20))]
METRICS = ("ndcg", "precision", "recall", "map")


def tasks(papers, cut, last=None):
    candidates = {p["id"] for p in papers if 0 < (p.get("year") or 0) <= cut}
    found = []
    for paper in sorted(papers, key=lambda p: p["id"]):
        year = paper.get("year") or 0
        if year <= cut or (last and year > last):
            continue
        references = sorted(candidates.intersection(paper.get("references", [])))
        if len(references) >= 6:
            found.append(dict(source=paper["id"], year=year, question=paper["title"], relevant=references))
    return found


def ranking(engine, question, setting):
    """setting is a search ("bm25") or a search, a recommender and a number of hits ("bm25+graph@5")."""
    if "+" not in setting:
        return retrieve(engine, question, setting, seeds=0)
    search, rest = setting.split("+")
    expander, seeds = rest.split("@")
    return retrieve(engine, question, search, int(seeds), expander)


def score(engine, task, setting):
    top10 = ranking(engine, task["question"], setting)[:10]
    m = ranking_metrics(top10, task["relevant"])
    return dict(top10=top10, ndcg=m["ndcg_at_10"], precision=m["precision_at_10"], recall=m["recall_at_10"],
                map=m["map"])


def engine_at(papers, vectors, cut):
    """The engine of the papers up to the cut year, with their vectors."""
    rows = [i for i, p in enumerate(papers) if 0 < (p.get("year") or 0) <= cut]
    return MiningEngine([papers[i] for i in rows], vectors[rows])


def paired(observations, a, b):
    delta = [t["methods"][a]["ndcg"] - t["methods"][b]["ndcg"] for t in observations]
    return dict(mean=float(np.mean(delta)), ci95=bootstrap_mean(delta))


def main():
    path = ROOT / "data/papers.jsonl"
    papers = [json.loads(line) for line in path.open() if line.strip()]
    vectors, embedded = document_vectors(papers, ROOT / "artifacts/bge.npz")
    assert not embedded, "run scripts/embed_corpus.py first"

    engine = engine_at(papers, vectors, VALIDATION)
    validation = tasks(papers, VALIDATION, last=VALIDATION + 2)
    chosen_by = {s: float(np.mean([score(engine, t, s)["ndcg"] for t in validation])) for s in [*SETTINGS, "hybrid"]}
    chosen = max(SETTINGS, key=chosen_by.get)
    print("validation", {s: round(v, 4) for s, v in chosen_by.items()}, "chosen", chosen, flush=True)

    engine = engine_at(papers, vectors, TEST)
    test = tasks(papers, TEST)
    test1 = [t["source"] for t in json.loads((ROOT / "artifacts/temporal_recovery.json").read_text())["observations"]]
    assert [t["source"] for t in test] == test1, "Test 4 must use the papers of Test 1"
    observations, seconds = [], {}
    for task in test:
        methods = {}
        for setting in dict.fromkeys(["hybrid", *SEARCHES, chosen]):
            started = time.perf_counter()
            methods[setting] = score(engine, task, setting)
            seconds.setdefault(setting, []).append(time.perf_counter() - started)
        observations.append(dict(source=task["source"], year=task["year"], question=task["question"],
                                 relevant=task["relevant"], methods=methods))
    summary = {m: {k: float(np.mean([t["methods"][m][k] for t in observations])) for k in METRICS}
               for m in observations[0]["methods"]}
    for m in summary:
        summary[m]["ndcg_ci95"] = bootstrap_mean([t["methods"][m]["ndcg"] for t in observations])
        summary[m]["ms_p50"] = float(np.median(seconds[m]) * 1000)
    relevant = [set(t["relevant"]) for t in observations]
    top = {m: [set(t["methods"][m]["top10"]) for t in observations] for m in (chosen, "bm25_embedding")}
    added = [a - b for a, b in zip(top[chosen], top["bm25_embedding"])]
    dropped = [b - a for a, b in zip(top[chosen], top["bm25_embedding"])]
    delta = [t["methods"][chosen]["ndcg"] - t["methods"]["bm25_embedding"]["ndcg"] for t in observations]
    cocitation_step = dict(  # what the step changes in the first ten papers of the merged search
        papers_to_find_per_task=float(np.mean([len(r) for r in relevant])),
        new_in_top10=float(np.mean([len(a) for a in added])),
        new_to_find=float(np.mean([len(a & r) for a, r in zip(added, relevant)])),
        dropped_to_find=float(np.mean([len(d & r) for d, r in zip(dropped, relevant)])),
        tasks_better=sum(d > 0 for d in delta), tasks_equal=sum(d == 0 for d in delta),
        tasks_worse=sum(d < 0 for d in delta))
    result = dict(
        corpus_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        protocol="Question: the title of a paper published after the cut year. Papers to find: all its references "
                 "up to the cut year. Candidates: papers up to the cut year. A setting a+b@k runs search a, starts "
                 "recommender b from the k best hits and merges both lists by reciprocal rank fusion (k = 60).",
        validation=dict(cut_year=VALIDATION, last_year=VALIDATION + 2, tasks=len(validation), ndcg=chosen_by),
        chosen=chosen, test=dict(cut_year=TEST, tasks=len(test)), summary=summary, cocitation_step=cocitation_step,
        paired=dict(embedding_minus_bm25=paired(observations, "embedding", "bm25"),
                    merged_minus_bm25=paired(observations, "bm25_embedding", "bm25"),
                    merged_minus_hybrid=paired(observations, "bm25_embedding", "hybrid"),
                    merged_minus_embedding=paired(observations, "bm25_embedding", "embedding"),
                    chosen_minus_merged=paired(observations, chosen, "bm25_embedding"),
                    chosen_minus_bm25=paired(observations, chosen, "bm25")),
        observations=observations)
    (ROOT / "artifacts/rag_retrieval.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in ("chosen", "summary", "paired")}, indent=1))


if __name__ == "__main__":
    main()
