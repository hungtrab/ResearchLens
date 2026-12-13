"""Train paired rankers with the same historical tasks as the slide benchmark."""
import argparse
import pickle
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from researchlens.corpus import read_jsonl
from researchlens.evaluation import cut_engine
from researchlens.ltr import COUPLING_SIGNALS, SIGNALS, candidates, with_ranks
from scripts.train_ltr import APP_LEARNER, MASKS, TRAIN_CUTOFFS, VALIDATION_CUTOFF, WINDOW
from scripts.train_ltr import author_tasks, learner, masked_tasks

ROOT = Path(__file__).resolve().parents[1]


def without_test_links(papers, split):
    hidden = {(task["paper_id"], target) for task in split for target in task["relevant"]}
    return [dict(paper, references=[ref for ref in paper.get("references", []) if (paper["id"], ref) not in hidden])
            for paper in papers]


def train(papers):
    features = {False: [], True: []}
    labels = {False: [], True: []}
    counts = {}
    for cutoff in TRAIN_CUTOFFS:
        engine = cut_engine(papers, cutoff)
        last = min(cutoff + WINDOW, 2020)
        masks = MASKS[:1] if cutoff == VALIDATION_CUTOFF else MASKS
        tasks = list(masked_tasks(papers, engine, cutoff, last, masks)) + list(author_tasks(papers, engine, cutoff, last))
        counts[cutoff] = len(tasks)
        for _, seeds, targets in tasks:
            base = engine.base_scores(seeds)
            for coupling in (False, True):
                ids, rows = candidates(engine, seeds, base, coupling=coupling)
                features[coupling].append(with_ranks(rows))
                labels[coupling].extend(pid in targets for pid in ids)
        print(f"{cutoff}: {len(tasks)} training tasks", flush=True)
    models = {}
    for coupling, signals in ((False, SIGNALS), (True, COUPLING_SIGNALS)):
        model = learner(APP_LEARNER).fit(np.vstack(features[coupling]), labels[coupling])
        models["ltr_coupling" if coupling else "ltr"] = dict(model=model, signals=signals)
    return dict(models=models, tasks_by_cutoff=counts, last_label_year=2020)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    papers = read_jsonl(ROOT / "data/papers.jsonl")
    split = read_jsonl(ROOT / "artifacts/recommendation_split.jsonl")
    with threadpool_limits(limits=1):
        bundle = train(without_test_links(papers, split))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as handle:
        pickle.dump(bundle, handle)
    print(f"Saved both rankers from {sum(bundle['tasks_by_cutoff'].values()):,} matched training tasks")


if __name__ == "__main__":
    main()
