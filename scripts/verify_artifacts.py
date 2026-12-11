"""Check the saved data, splits and results against each other, apart from the code that wrote them.
Run: uv run python -m scripts.verify_artifacts"""
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

from researchlens.catalog import title_key
from researchlens.embedding import digest, paper_text
from researchlens.evaluation import TEST_FILES
from researchlens.ltr import SIGNALS
from researchlens.mining import HALF_LIFE
from researchlens.reviews import deduplicate

ROOT = Path(__file__).resolve().parents[1]


def rows(path):
    with open(ROOT / path, encoding="utf8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load(path):
    return json.loads((ROOT / path).read_text())


def sha(path):
    return hashlib.sha256((ROOT / path).read_bytes()).hexdigest()


def check_data(results, papers, reviews):
    ids = {p["id"] for p in papers}
    assert len(ids) == len(papers), "Duplicate paper ids"
    assert all(r["paper_id"] in ids for r in reviews), "A review of a paper outside the corpus"
    assert len(deduplicate(reviews)) == len(reviews), "Duplicate reviews"
    assert results["corpus_sha256"] == sha("data/papers.jsonl"), "The corpus changed since the evaluation"
    assert results["reviews_sha256"] == sha("data/reviews.jsonl"), "The reviews changed since the evaluation"
    provenance = load("data/provenance.json")
    for name in ("papers", "reviews"):
        assert provenance["files"][name] == sha(f"data/{name}.jsonl"), f"{name}.jsonl differs from its provenance"
    papers_in = {s: {r["paper_id"] for r in reviews if r["split"] == s} for s in ("train", "dev", "test")}
    assert not (papers_in["train"] & papers_in["dev"] or papers_in["train"] & papers_in["test"]
                or papers_in["dev"] & papers_in["test"]), "One paper has reviews in two review splits"
    vectors = np.load(ROOT / "artifacts/bge.npz")
    assert vectors["ids"].tolist() == [p["id"] for p in papers], "The embedding vectors do not follow the corpus"
    assert vectors["digests"].tolist() == [digest(paper_text(p)) for p in papers], "A text changed since embedding"


def check_random_split(papers):
    """Test 3: in each task the saved papers and the hidden links split the source paper's references."""
    by_id = {p["id"]: p for p in papers}
    tasks = rows("artifacts/recommendation_split.jsonl")
    hidden = set()
    for t in tasks:
        assert not set(t["seeds"]) & set(t["relevant"])
        assert set(t["seeds"]) | set(t["relevant"]) == set(by_id[t["paper_id"]]["references"]) & set(by_id) - {t["paper_id"]}
        hidden.update((t["paper_id"], r) for r in t["relevant"])
    test3 = load("artifacts/random_split.json")
    assert len(tasks) == test3["tasks"] and len(hidden) == test3["hidden_links"]
    assert test3["split_sha256"] == sha("artifacts/recommendation_split.jsonl")
    assert [o["source"] for o in test3["observations"]] == [t["paper_id"] for t in tasks]
    return len(tasks), len(hidden)


def check_means(results):
    """Every mean in the result files equals the mean of the saved rows of single queries or tasks."""
    saved = rows("artifacts/retrieval_per_query.jsonl")
    for summary in results["retrieval"]["summary"]:
        group = [r for r in saved if r["method"] == summary["method"]]
        assert len(group) == summary["n"]
        for metric in ("ndcg_at_10", "map", "precision_at_10", "mrr"):
            assert np.isclose(np.mean([r[metric] for r in group]), summary[metric], atol=1e-12)
    for name in (*TEST_FILES, "temporal_recovery_fresh_2026.json"):
        test = load(f"artifacts/{name}")
        for method, summary in test["summary"].items():
            for metric, value in summary.items():
                assert np.isclose(np.mean([o["methods"][method][metric] for o in test["observations"]]), value,
                                  atol=1e-12), f"{name}: {method} {metric}"


def check_models():
    """The walk was chosen on the selection tasks of older cut years, and the learning to rank model reads the signals
    the app has."""
    walks = load("artifacts/walk_selection.json")
    assert walks["selection_tasks"] == sum(walks["tasks_by_year"].values())
    assert walks["selection_units"] < walks["selection_tasks"], "Tasks of one paper or author must be resampled together"
    assert max(map(int, walks["tasks_by_year"])) < 2020, "The walk was chosen with tasks from the test years"
    best = max(walks["settings"][1:], key=lambda s: s["selection"])  # the first row is cocitation, for reference
    assert walks["chosen"] == {"method": best["method"], "options": best["options"]}, "The walk is not the best one"
    assert walks["chosen"] == {"method": "p3", "options": {"half_life": HALF_LIFE}}, "The app runs another walk"
    assert tuple(load("artifacts/ltr_model.json")["signals"]) == SIGNALS


def check_fresh(papers):
    """The papers of 2026 are new to the corpus, which ends in 2025, and the test read this very file."""
    fresh, ids = rows("data/fresh_2026.jsonl"), {p["id"] for p in papers}
    run = load("artifacts/temporal_recovery_fresh_2026.json")
    assert max(p["year"] for p in papers) <= 2025 and all(w["year"] == 2026 and w["id"] not in ids for w in fresh)
    assert run["later_papers"]["sha256"] == sha("data/fresh_2026.jsonl")
    assert run["corpus_sha256"] == sha("data/papers.jsonl")
    return run["tasks"]


def check_citations(papers):
    """Each citation sentence belongs to a citation link of the graph and has one label with its probability. The
    sentences stay out of the repository, so a clone has them only after make citations."""
    if not (ROOT / "data/citation_contexts.jsonl").exists():
        return None
    links = {(p["id"], r) for p in papers for r in p.get("references") or []}
    sentences = rows("data/citation_contexts.jsonl")
    assert len(sentences) == load("artifacts/citation_sentiment.json")["corpus"]["links_with_sentences"]
    assert all((s["citing"], s["cited"]) in links and len(s["labels"]) == len(s["confidence"]) == len(s["contexts"])
               for s in sentences)
    return sum(len(s["contexts"]) for s in sentences)


def check_neurips_reviews():
    """The crawled NeurIPS 2020 reviews are the ones the crawl summary and the test of review sentences describe. The
    reviews stay out of the repository, so a clone has them only after make reviews."""
    if not (ROOT / "data/neurips_reviews.jsonl").exists():
        return None
    crawl, tested, papers = load("artifacts/neurips_crawl.json"), load("artifacts/review_sections.json"), rows(
        "data/neurips_reviews.jsonl")
    assert crawl["file_sha256"] == sha("data/neurips_reviews.jsonl")
    assert len(papers) == crawl["pages"] == sum(tested["papers"].values())
    assert sum(len(p["reviews"]) for p in papers) == crawl["reviews"] == tested["reviews"]
    assert sorted(p["paper_id"] for p in papers if p["paper_id"]) == crawl["papers_in_corpus"]
    return crawl["reviews"]


def check_catalog():
    if not (ROOT / "data/conferences/papers.jsonl").is_file():
        return None
    manifest = load("data/conferences/manifest.json")
    papers = rows("data/conferences/papers.jsonl")
    assert manifest["sha256"] == sha("data/conferences/papers.jsonl")
    assert len(papers) == manifest["papers"] == len({p["id"] for p in papers})
    assert len({(p["conference"], p["year"], title_key(p["title"])) for p in papers}) == len(papers)
    counts = Counter((p["conference"], p["year"]) for p in papers)
    assert all(counts[c["conference"], c["year"]] == c["papers"] for c in manifest["coverage"])
    measured = load("artifacts/catalog_results.json")
    assert measured["source_sha256"] == manifest["sha256"] and measured["papers"] == len(papers)
    assert measured["abstracts"] == sum(bool(p["abstract"]) for p in papers)
    times = [m["elapsed_ms"] for m in measured["measurements"]]
    assert measured["latency"]["queries"] == len(times) == 100
    for percentile in (50, 95):
        assert np.isclose(measured["latency"][f"p{percentile}_ms"], np.percentile(times, percentile))
    return len(papers)


def check_reading_neighborhood(papers):
    workspace = rows("data/reading_neighborhood.jsonl")
    base_ids = {p["id"] for p in papers}
    added_ids = {p["id"] for p in workspace}
    assert len(added_ids) == len(workspace) and not base_ids & added_ids, "Duplicate reading neighborhood ID"
    for paper in workspace:
        sources = paper["reference_sources"] if paper["references"] else paper.get("reference_sources", {})
        assert set(sources) == set(paper["references"]), "A reading neighborhood reference lacks provenance"
        assert set(sources) <= base_ids | added_ids, "A reading neighborhood reference is outside the workspace"
        assert all(url.startswith("https://") for url in sources.values()), "Invalid citation source URL"
    return len(workspace), sum(len(p["references"]) for p in workspace)


def main():
    results = load("artifacts/results.json")
    papers, reviews = rows("data/papers.jsonl"), rows("data/reviews.jsonl")
    check_data(results, papers, reviews)
    tasks, hidden = check_random_split(papers)
    check_means(results)
    check_models()
    neighborhood_papers, neighborhood_links = check_reading_neighborhood(papers)
    catalog = check_catalog()
    fresh, sentences, neurips = check_fresh(papers), check_citations(papers), check_neurips_reviews()
    optional = {"conference catalog": catalog, "citation sentences": sentences, "NeurIPS reviews": neurips}
    print(json.dumps(dict(verified=True, papers=len(papers), reviews=len(reviews), test3_tasks=tasks,
                          test3_hidden_links=hidden, catalog_papers=catalog, tasks_2026=fresh,
                          citation_sentences=sentences, neurips_reviews=neurips,
                          neighborhood_papers=neighborhood_papers, neighborhood_links=neighborhood_links,
                          optional_data_not_loaded=[name for name, value in optional.items() if value is None],
                          checks=["ids", "reviews", "data hashes", "review splits", "embedding vectors",
                                  "Test 3 split", "means of saved rows", "walk choice", "model signals",
                                  "papers of 2026", "reading neighborhood",
                                  *(name for name, value in optional.items() if value is not None)]), indent=2))


if __name__ == "__main__":
    main()
