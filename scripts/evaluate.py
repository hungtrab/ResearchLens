"""Graph statistics, the SciFact search check, Test 3 with diversity, review opinion mining and search latency.
Writes artifacts/results.json and the per query, per paper and per review rows behind it.
Run: uv run python scripts/evaluate.py --tasks 120"""
import argparse
import csv
import hashlib
import json
import os
import platform
import time
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import httpx
import networkx as nx
import numpy as np
import sklearn
from scipy.stats import spearmanr
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from researchlens import embedding
from researchlens.embedding import document_vectors, save_vectors
from researchlens.evaluation import bootstrap_mean, ranking_metrics, summarize
from researchlens.mining import MiningEngine, opinion
from researchlens.reviews import (LABELS, RATING_ALPHA, RATING_ALPHAS, deduplicate, rating_label, train_model,
                                  train_rating_model)

ROOT = Path(__file__).resolve().parents[1]
OUT, DATA = ROOT / "artifacts", ROOT / "data"
SCIFACT_URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
PREFIX = "Represent this sentence for searching relevant passages: "  # the bge model card suggests it for queries
# Test 3 rankers: the app's recommend() method and its MMR diversity weight.
STEPS = ["graph", "retrieval", "recommendation", "opinion", "latency"]
RANKERS = {"popular": ("popular", 0), "content": ("content", 0), "graph": ("graph", 0), "hybrid": ("hybrid", 0),
           "hybrid_mmr": ("hybrid", 0.15)}


def read_rows(path):
    with open(path, encoding="utf8") as f:
        return [json.loads(line) for line in f if line.strip()]


def save_rows(name, rows):
    (OUT / name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf8")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_scifact():
    archive = DATA / "raw/scifact.zip"
    if not archive.exists():
        response = httpx.get(SCIFACT_URL, timeout=120, follow_redirects=True)
        response.raise_for_status()
        archive.write_bytes(response.content)
    if not (DATA / "scifact/corpus.jsonl").exists():
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():
                if not (DATA / name).resolve().is_relative_to(DATA.resolve()):
                    raise ValueError("Unsafe archive path")
            z.extractall(DATA)
    corpus = read_rows(DATA / "scifact/corpus.jsonl")
    queries = {q["_id"]: q["text"] for q in read_rows(DATA / "scifact/queries.jsonl")}
    return archive, corpus, queries, read_qrels("test")


def read_qrels(split):
    qrels = defaultdict(set)
    with open(DATA / f"scifact/qrels/{split}.tsv") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if int(row["score"]) > 0:
                qrels[row["query-id"]].add(row["corpus-id"])
    return qrels


def retrieval():
    """TF-IDF, BM25, the search by embedding and the merged search on the SciFact test claims, to choose the default
    of the search box. Whether a query gets the prefix of the model card is chosen on the train claims."""
    archive, corpus, queries, qrels = load_scifact()
    docs = [{"id": d["_id"], "title": d["title"], "abstract": d["text"], "references": []} for d in corpus]
    cache = DATA / "raw/scifact_bge.npz"
    vectors, embedded = document_vectors(docs, cache)
    if embedded:
        save_vectors(cache, docs, vectors)
    engine = MiningEngine(docs, vectors)
    train = sorted(read_qrels("train").items())
    prefix_ndcg = {}
    for name, prefix in (("none", ""), ("model_card", PREFIX)):
        scores = embedding.embed([prefix + queries[qid] for qid, _ in train]) @ vectors.T
        prefix_ndcg[name] = float(np.mean([ranking_metrics([engine.ids[i] for i in np.argsort(-row)[:10]],
                                                           relevant)["ndcg_at_10"]
                                           for row, (_, relevant) in zip(scores, train)]))
    rows = []
    for method in ("tfidf", "bm25", "embedding", "bm25_embedding"):
        for qid, relevant in sorted(qrels.items()):
            start = time.perf_counter()
            if "embedding" in method:
                found = engine.search(queries[qid], method, limit=len(docs), syntax=False)["items"]
                ranked = [x["id"] for x in found]
            else:
                scores = engine.lexical_scores(queries[qid], method)
                order = sorted(range(len(engine.ids)), key=lambda i: (-scores[i], engine.ids[i]))
                ranked = [engine.ids[i] for i in order if scores[i] > 0]
            elapsed = (time.perf_counter() - start) * 1000
            rows.append(dict(query_id=qid, method=method, latency_ms=elapsed, **ranking_metrics(ranked, relevant)))
    save_rows("retrieval_per_query.jsonl", rows)
    by = {m: {r["query_id"]: r["ndcg_at_10"] for r in rows if r["method"] == m} for m in ("bm25", "embedding",
                                                                                         "bm25_embedding")}

    def paired(a, b):
        delta = [by[a][q] - by[b][q] for q in sorted(qrels)]
        return dict(mean=float(np.mean(delta)), ci95=bootstrap_mean(delta))
    return {
        "dataset": "BEIR SciFact test: 5,183 scientific abstracts / 300 held-out claims",
        "documents": len(corpus),
        "queries": len(qrels),
        "source": "https://github.com/beir-cellar/beir",
        "archive_sha256": sha(archive),
        "qrels_sha256": sha(DATA / "scifact/qrels/test.tsv"),
        "protocol": "Fixed BM25 k1=1.5 b=0.75 against sublinear TF-IDF. Both index the title twice and the abstract. "
                    "All documents are candidates. The search by embedding (bge-small-en-v1.5, title and abstract) "
                    "keeps the 100 closest documents; the merged search fuses them with the 100 best by BM25. No "
                    "tuning on the test claims.",
        "embedding_model": f"{embedding.MODEL}@{embedding.REVISION}",
        "query_prefix_train_ndcg_at_10": dict(prefix_ndcg, claims=len(train)),
        "summary": summarize(rows, ["ndcg_at_10", "map", "precision_at_10", "recall_at_10", "mrr", "latency_ms"]),
        "paired_ndcg_at_10": {"embedding_minus_bm25": paired("embedding", "bm25"),
                              "merged_minus_bm25": paired("bm25_embedding", "bm25"),
                              "merged_minus_embedding": paired("bm25_embedding", "embedding")},
    }


def holdout_split(engine, n_tasks, rng):
    """Test 3: a third of the references of random papers with at least six, hidden from the graph."""
    eligible = sorted(p for p in engine.ids if engine.graph.out_degree(p) >= 6)
    chosen = sorted(rng.choice(eligible, size=min(n_tasks, len(eligible)), replace=False).tolist())
    tasks = []
    for pid in chosen:
        refs = sorted(engine.graph.successors(pid))
        hidden = set(rng.choice(refs, size=max(1, len(refs) // 3), replace=False).tolist())
        tasks.append({"paper_id": pid, "seeds": [r for r in refs if r not in hidden], "relevant": sorted(hidden)})
    return eligible, tasks


def recommendations(engine, n_tasks=120):
    """Test 3 for the single signals, the hybrid, and the hybrid with MMR, through the app's recommend()."""
    eligible, tasks = holdout_split(engine, n_tasks, np.random.default_rng(42))
    held = {(t["paper_id"], r) for t in tasks for r in t["relevant"]}
    train = MiningEngine([dict(p, references=[r for r in p.get("references", []) if (p["id"], r) not in held])
                          for p in engine.papers])
    assert not any(train.graph.has_edge(a, b) for a, b in held)
    save_rows("recommendation_split.jsonl", tasks)
    rows, coverage = [], defaultdict(set)
    for task in tasks:
        for name, (method, diversity) in RANKERS.items():
            items = train.recommend(task["seeds"], limit=11, method=method, diversity=diversity)["items"]
            ranked = [item["id"] for item in items if item["id"] != task["paper_id"]][:10]
            top = [train.pos[pid] for pid in ranked]
            similarity = (train.tfidf[top] @ train.tfidf[top].T).toarray()
            spread = 1 - float(similarity[np.triu_indices(len(top), 1)].mean())
            rows.append(dict(paper_id=task["paper_id"], method=name, diversity=spread,
                             **ranking_metrics(ranked, task["relevant"])))
            coverage[name].update(ranked)
    save_rows("recommendation_per_paper.jsonl", rows)
    summary = summarize(rows, ["recall_at_10", "ndcg_at_10", "precision_at_10", "mrr", "diversity"])
    for s in summary:
        s["catalog_coverage"] = len(coverage[s["method"]]) / len(train.ids)
    by_task = defaultdict(dict)
    for r in rows:
        by_task[r["paper_id"]][r["method"]] = r["ndcg_at_10"]
    gains = [scores["hybrid"] - scores["content"] for scores in by_task.values()]
    return {
        "tasks": len(tasks),
        "eligible_sources": len(eligible),
        "masked_edges": len(held),
        "train_edges": train.graph.number_of_edges(),
        "protocol": f"Random reference holdout: {len(tasks)} source papers with at least six references in the "
                    "corpus lose a third of them before any graph score is computed. The rest form the library. "
                    "Rankings come from the app's recommend(); the source paper is dropped from each list.",
        "split_sha256": sha(OUT / "recommendation_split.jsonl"),
        "summary": summary,
        "paired_hybrid_minus_content_ndcg": {"mean": float(np.mean(gains)), "ci95": bootstrap_mean(gains)},
        "limitations": "Citation recovery stands in for reading; there are no user interactions. Papers newer than "
                       "the hidden links stay in the graph.",
    }


def cluster_interval(score, test):
    """95% bootstrap interval of score(indices) over test papers, since reviews of one paper are not independent."""
    rng = np.random.default_rng(42)
    papers = sorted({r["paper_id"] for r in test})
    by_paper = {p: [i for i, r in enumerate(test) if r["paper_id"] == p] for p in papers}
    values = []
    for _ in range(1000):
        sample = np.array([i for p in rng.choice(papers, len(papers), replace=True) for i in by_paper[p]])
        values.append(score(sample))
    return [float(x) for x in np.quantile(values, [0.025, 0.975])]


def rmse(gold, predicted):
    return float(np.sqrt(np.mean((np.asarray(gold) - np.asarray(predicted)) ** 2)))


def rating_eval(rows, train, dev, test):
    """The reviewer's score from the text. The ridge penalty is the one with the lowest RMSE on dev."""
    dev_rmse = {str(a): rmse([r["rating"] for r in dev], train_rating_model(rows, a).predict([r["text"] for r in dev]))
                for a in RATING_ALPHAS}
    gold = np.array([r["rating"] for r in test])
    predicted = {"train_mean": np.full(len(test), np.mean([r["rating"] for r in train])),
                 "tfidf_ridge": train_rating_model(rows).predict([r["text"] for r in test])}
    summary = [{"method": name, "rmse": rmse(gold, p), "mae": float(np.mean(np.abs(gold - p))),
                "rmse_ci95": cluster_interval(lambda s, p=p: rmse(gold[s], p[s]), test)}
               for name, p in predicted.items()]
    ridge, mean = predicted["tfidf_ridge"], predicted["train_mean"]
    difference = cluster_interval(lambda s: rmse(gold[s], ridge[s]) - rmse(gold[s], mean[s]), test)
    return {"alpha": RATING_ALPHA, "dev_rmse": dev_rmse, "summary": summary,
            "ridge_minus_mean_rmse": {"mean": rmse(gold, ridge) - rmse(gold, mean), "ci95": difference}}


def review_eval(reviews):
    """Critical, mixed or positive from the review text, on PeerRead's paper disjoint split."""
    rows = deduplicate(reviews)
    groups = {split: {r["paper_id"] for r in rows if r["split"] == split} for split in ("train", "dev", "test")}
    assert not (groups["train"] & groups["test"] or groups["train"] & groups["dev"] or groups["test"] & groups["dev"])
    train, dev, test = ([r for r in rows if r["split"] == split] for split in ("train", "dev", "test"))
    model = train_model(rows)
    y = [rating_label(r["rating"]) for r in test]
    majority = Counter(rating_label(r["rating"]) for r in train).most_common(1)[0][0]
    predictions = {
        "majority": [majority] * len(test),
        "aspect_lexicon": [opinion(r["text"])["label"] for r in test],
        "tfidf_logreg": model.predict([r["text"] for r in test]).tolist(),
    }
    summary, per_review = [], []
    for name, predicted in predictions.items():
        summary.append({
            "method": name,
            "accuracy": float(accuracy_score(y, predicted)),
            "macro_f1": float(f1_score(y, predicted, labels=LABELS, average="macro", zero_division=0)),
            "macro_f1_ci95": cluster_interval(lambda i, p=np.array(predicted): f1_score(
                np.array(y)[i], p[i], labels=LABELS, average="macro", zero_division=0), test),
            "confusion_matrix": confusion_matrix(y, predicted, labels=LABELS).tolist(),
            "classification_report": classification_report(y, predicted, labels=LABELS, output_dict=True,
                                                           zero_division=0),
        })
        per_review.extend({"review_id": r["id"], "paper_id": r["paper_id"], "method": name, "gold_proxy": label,
                           "prediction": p} for r, label, p in zip(test, y, predicted))
    save_rows("review_predictions.jsonl", per_review)
    dev_predicted = model.predict([r["text"] for r in dev])
    return {
        "dataset": "PeerRead ICLR 2017 scored reviews",
        "split_sizes": {s: sum(r["split"] == s for r in rows) for s in groups},
        "paper_counts": {s: len(v) for s, v in groups.items()},
        "test_label_counts": dict(Counter(y)),
        "labels": LABELS,
        "protocol": "Official paper disjoint train/dev/test split. Repeated texts within a paper are removed. "
                    "Trained on train reviews only, fixed C=1. Score up to 4 critical, 5 or 6 mixed, from 7 "
                    "positive. 95% bootstrap intervals over test papers, 1000 samples.",
        "dev_macro_f1": float(f1_score([rating_label(r["rating"]) for r in dev], dev_predicted, labels=LABELS,
                                       average="macro", zero_division=0)),
        "summary": summary,
        "rating": rating_eval(rows, train, dev, test),
        "limitations": "Labels come from reviewer scores, not from annotated sentences. The aspect rules have no "
                       "labeled aspect benchmark.",
    }


def graph_eval(engine):
    in_degree = np.array([engine.graph.in_degree(p) for p in engine.ids])
    external = np.array([p.get("citations", 0) for p in engine.papers])
    groups = defaultdict(set)
    for pid, community in engine.communities.items():
        groups[community].add(pid)
    modularity = nx.community.modularity(engine.graph.to_undirected(), list(groups.values()))
    return dict(engine.stats(),
                pagerank_indegree_spearman=float(spearmanr(engine.pr, in_degree).statistic),
                pagerank_external_citations_spearman=float(spearmanr(engine.pr, external).statistic),
                modularity=float(modularity), direction="citing -> cited", damping=0.85,
                isolated_sources=dict(Counter(engine.by_id[p]["source"] for p in nx.isolates(engine.graph))),
                community_algorithm="Louvain on undirected projection, seed 42")


def latency(engine):
    queries = ["graph neural networks", "recommender systems", "sentiment analysis", "knowledge graphs",
               "reinforcement learning", "information retrieval", "deep learning", "large language models"]
    result = []
    for method in ("bm25", "tfidf", "hybrid", "embedding", "bm25_embedding"):
        for q in queries:
            engine.search(q, method)
        elapsed = []
        for _ in range(10):
            for q in queries:
                start = time.perf_counter()
                engine.search(q, method)
                elapsed.append((time.perf_counter() - start) * 1000)
        result.append({"method": method, "runs": len(elapsed), "p50_ms": float(np.median(elapsed)),
                       "p95_ms": float(np.percentile(elapsed, 95))})
    return {"scope": "Warm in-process search with filtering, ranking and top 20 serialization; no HTTP. Eight "
                     "queries, ten repetitions, one process. The searches by embedding include embedding the query "
                     "on the CPU.", "summary": result}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=int, default=120)
    parser.add_argument("--steps", nargs="+", choices=STEPS, default=STEPS,
                        help="run only these steps and keep the other results in results.json")
    args = parser.parse_args()
    if args.tasks < 1:
        parser.error("--tasks must be positive")
    OUT.mkdir(exist_ok=True)
    papers = read_rows(DATA / "papers.jsonl")
    engine = MiningEngine(papers, document_vectors(papers, OUT / "bge.npz")[0])
    result = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "seed": 42,
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "processor": platform.processor(), "cpu_count": os.cpu_count(), "numpy": np.__version__,
                        "sklearn": sklearn.__version__, "networkx": nx.__version__},
        "corpus_sha256": sha(DATA / "papers.jsonl"),
        "reviews_sha256": sha(DATA / "reviews.jsonl"),
    }
    steps = {"graph": lambda: graph_eval(engine), "retrieval": retrieval,
             "recommendation": lambda: recommendations(engine, args.tasks),
             "opinion": lambda: review_eval(read_rows(DATA / "reviews.jsonl")), "latency": lambda: latency(engine)}
    if set(args.steps) != set(STEPS):
        result = dict(json.loads((OUT / "results.json").read_text()), **result)
    for name in args.steps:
        result[name] = steps[name]()
        print(name, "done", flush=True)
    (OUT / "results.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf8")
    print("Saved", OUT / "results.json", flush=True)


if __name__ == "__main__":
    main()
