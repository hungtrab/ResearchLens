"""Test 1, temporal split: the graph keeps only papers up to the cut year. For each later paper with at least six
references in that graph, a third of its references are hidden and the rest are the saved library.

    uv run python scripts/evaluate_temporal.py                # cut year 2020, the main test
    uv run python scripts/evaluate_temporal.py --cutoff 2021  # the same test with another cut year
    uv run python scripts/evaluate_temporal.py --with-arxiv   # missing abstracts filled from the arXiv crawl
    uv run python scripts/evaluate_temporal.py --without-late-versions  # without citations only later versions hold
    uv run python scripts/evaluate_temporal.py --cutoff 2025 --later data/fresh_2026.jsonl  # papers of 2026

The learning to rank models were trained on graphs cut at 2010-2018 with tasks from papers up to 2020, so cut years
from 2020 on never test on a paper seen in training."""
import argparse
import hashlib
import json
import random
from pathlib import Path

from researchlens.evaluation import bootstrap_mean, cut_engine, run_task, summarize_tasks, year
from researchlens.ltr import LTRModel

ROOT = Path(__file__).resolve().parents[1]


def load_ltr():
    return LTRModel.load(ROOT / "artifacts/ltr_model.pkl")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cutoff", type=int, default=2020)
    parser.add_argument("--with-arxiv", action="store_true", help="fill missing abstracts from data/arxiv.jsonl")
    parser.add_argument("--without-late-versions", action="store_true",
                        help="drop the citations that only a later version of a merged record holds, listed in "
                             "artifacts/merged_versions.json by scripts/check_merged_versions.py")
    parser.add_argument("--later", type=Path, help="test on the papers of this file, such as data/fresh_2026.jsonl "
                                                   "from scripts/collect_fresh.py, instead of the later corpus papers")
    args = parser.parse_args()
    cutoff = args.cutoff
    path = ROOT / "data/papers.jsonl"
    with path.open() as source:
        papers = [json.loads(line) for line in source if line.strip()]
    filled = {}
    if args.with_arxiv:  # the abstracts that the arXiv crawler found for papers without one
        found = {r["id"]: r["abstract"] for r in map(json.loads, (ROOT / "data/arxiv.jsonl").open())}
        filled = {p["id"]: found[p["id"]] for p in papers if not (p.get("abstract") or "").strip() and found.get(p["id"])}
        papers = [dict(p, abstract=filled[p["id"]]) if p["id"] in filled else p for p in papers]
    if args.without_late_versions:
        late = {(e["source"], e["target"])
                for e in json.loads((ROOT / "artifacts/merged_versions.json").read_text())["edges_list"]}
        papers = [dict(p, references=[r for r in p.get("references", []) if (p["id"], r) not in late]) for p in papers]
    engine = cut_engine(papers, cutoff)
    candidates = set(engine.ids)
    ltr = load_ltr()
    later = papers if args.later is None else [json.loads(line) for line in args.later.open() if line.strip()]
    observations = []
    for paper in sorted(later, key=lambda p: p["id"]):
        if year(paper) <= cutoff:
            continue
        references = sorted(candidates.intersection(paper.get("references", [])))
        if len(references) < 6:
            continue
        rng = random.Random(f"42:{paper['id']}")
        hidden = set(rng.sample(references, len(references) // 3))
        seeds = sorted(set(references) - hidden)
        methods = run_task(engine, seeds, hidden, ltr)
        assert all(not set(r["top10"]) & set(seeds) and set(r["top10"]) <= candidates for r in methods.values())
        observations.append(dict(source=paper["id"], year=paper["year"], seeds=seeds, targets=sorted(hidden),
                                 methods=methods))

    summary, paired = summarize_tasks(observations)
    result = dict(cutoff_year=cutoff, corpus_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                  historical_papers=len(engine.ids), historical_edges=engine.graph.number_of_edges(),
                  tasks=len(observations), hidden_edges=sum(len(t["targets"]) for t in observations),
                  summary=summary, paired=paired, observations=observations)
    if args.later is not None:
        result["later_papers"] = dict(file=args.later.name, papers=len(later),
                                      sha256=hashlib.sha256(args.later.read_bytes()).hexdigest())
        name = f"temporal_recovery_{args.later.stem}"
    else:
        name = "temporal_recovery" if cutoff == 2020 else f"temporal_recovery_{cutoff}"
    variant = "arxiv" if args.with_arxiv else "versions" if args.without_late_versions else None
    if variant:  # paired against the run on the snapshot alone, which must exist
        base = json.loads((ROOT / f"artifacts/{name}.json").read_text())["observations"]
        assert [t["source"] for t in base] == [t["source"] for t in observations]
        name += "_" + variant
        if args.with_arxiv:
            result["abstracts_filled"] = len(filled)
            inside = set(filled) & candidates
            result["filled_in_cut_graph"] = len(inside)
            result["tasks_with_filled_paper"] = sum(bool(inside & (set(t["seeds"]) | set(t["targets"])))
                                                    for t in observations)
            result["filled_targets"] = sum(len(inside & set(t["targets"])) for t in observations)
        key = "arxiv_minus_snapshot" if args.with_arxiv else "without_late_versions_minus_snapshot"
        result[key] = {}
        for method in observations[0]["methods"]:
            delta = [t["methods"][method]["ndcg"] - b["methods"][method]["ndcg"] for t, b in zip(observations, base)]
            result[key][method] = dict(mean=sum(delta) / len(delta), ci95=bootstrap_mean(delta))
    (ROOT / "artifacts" / f"{name}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "observations"}, indent=2))


if __name__ == "__main__":
    main()
