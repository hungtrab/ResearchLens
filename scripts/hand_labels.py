"""Labels by hand, for two checks that only people can make. We fixed this protocol in the commit that added this
script, before anyone labeled a sentence.

Citation sentences of our field. The classifier of citation sentences learned from Athar's sentences of computational
linguistics, and the app shows its labels on the sentences of our graph. We draw 250 different whole sentences of our
graph at random (seed 2026), each with a paper it cites. Two members of the group label the first 50, each on their
own, the first member the next 100 and the second member the last 100. Neither sees the label of any model. A sentence
is positive if it praises the cited paper or builds on it because it works well, negative if it points to a weakness
or a failure of the cited paper, and objective if it only names, describes or uses it. We report Cohen's kappa of the
two members on the 50 shared sentences, where the label of the first member then counts. On all 250 we compare, once,
the labels the app shows with Athar's polar phrases and with always guessing objective, by macro F1 with 95% bootstrap
intervals over cited papers. If the polar phrases beat the labels of the app, with an interval of the difference below
zero, the app labels citation sentences with the polar phrases from then on. Otherwise it keeps the classifier.

Section labels of NeurIPS reviews. The test of scripts/evaluate_review_sections.py labels a sentence by its section.
One member labels 100 test sentences drawn at random from each of the three sections (seed 2026), mixed and shown
without their section, with the same three labels. For each section we report the share of its sentences whose label
by hand is the label of the section, and on all 300 the macro F1 of the classifier of that test against the labels by
hand and against the labels of the sections. This is the check of one person, and the report will say so.

    uv run python -m scripts.hand_labels sheets   # writes the sheets to fill in to data/hand_labels/
    uv run python -m scripts.hand_labels score    # reads the filled sheets, writes artifacts/hand_labels.json
"""
import csv
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import cohen_kappa_score

from researchlens.citations import readable
from scripts.check_review_labels import split
from scripts.collect import RAW
from scripts.evaluate import cluster_interval
from scripts.evaluate_citations import classifier, macro_f1, phrase_rule, rows_of
from scripts.evaluate_review_sections import POLARITY

ROOT = Path(__file__).resolve().parents[1]
SHEETS = ROOT / "data/hand_labels"
LABELS = {"p": "positive", "n": "negative", "o": "objective"}
GUIDE = """Write positive, negative or objective (or p, n, o) in the label column of each row, then save the sheet as
CSV under the same name. Label only what the sentence says, without looking anything up, and do not discuss the
sentences until both members have finished. Do not open key.json, which holds the labels of the models and the
sections.

Citation sheets: the label is what the sentence thinks of the cited paper, whose title is in the second column.
  positive   it praises the paper or builds on it because it works well: "[4] reaches the best accuracy on ..."
  negative   it points to a weakness or a failure of the paper: "However, [7] does not scale to large graphs."
  objective  it only names, describes or uses the paper: "We use the dataset of [2]." When unsure, objective.

Review sheet: each row is a sentence of a peer review. The label is what it says of the reviewed paper.
  positive   praise: "The experiments are thorough."
  negative   criticism, a weakness or a missing part: "The baselines are weak." A question that asks for a missing
             part is negative, any other question objective.
  objective  a summary or a neutral remark: "The paper proposes a new loss for ..."
"""


def citation_sample():
    """250 different whole sentences of our graph, each with a paper it cites and the label the app shows."""
    seen, pool = set(), []
    for row in map(json.loads, (ROOT / "data/citation_contexts.jsonl").open()):
        for text, label in zip(row["contexts"], row["labels"]):
            if readable(text) and text not in seen:
                seen.add(text)
                pool.append(dict(paper_id=row["cited"], text=text, app=label))
    return random.Random(2026).sample(pool, 250)


def review_sample():
    """100 test sentences of each labeled section of the NeurIPS test, mixed."""
    rng, test = random.Random(2026), split()[1]
    drawn = [r for section in POLARITY for r in rng.sample([r for r in test if r["section"] == section], 100)]
    rng.shuffle(drawn)
    return drawn


def write(path, rows, columns):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, [*columns, "label"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(dict(r, label="") for r in rows)


def sheets():
    if SHEETS.exists():
        sys.exit(f"{SHEETS} exists already; move it away to draw new sheets")
    SHEETS.mkdir(parents=True)
    titles = {p["id"]: p["title"] for p in map(json.loads, (ROOT / "data/papers.jsonl").open())}
    cites = [dict(r, id=f"c{i:03}", cited_title=titles.get(r["paper_id"], "")) for i, r in enumerate(citation_sample())]
    reviews = [dict(r, id=f"r{i:03}") for i, r in enumerate(review_sample())]
    for member, own in ((1, cites[50:150]), (2, cites[150:])):
        rows = cites[:50] + own
        random.Random(member).shuffle(rows)
        write(SHEETS / f"citations_member{member}.csv", rows, ["id", "cited_title", "text"])
    write(SHEETS / "reviews.csv", reviews, ["id", "text"])
    (SHEETS / "key.json").write_text(json.dumps({"citations": cites, "reviews": reviews}, indent=1))
    (SHEETS / "README.txt").write_text(GUIDE)
    print(f"wrote three sheets and their guide to {SHEETS}")


def read(path):
    """The labels of a filled sheet by id. A label may be written in full or by its first letter."""
    with path.open(newline="", encoding="utf-8-sig") as f:
        found = {r["id"]: r["label"].strip().lower() for r in csv.DictReader(f)}
    found = {i: LABELS.get(label, label) for i, label in found.items()}
    wrong = [i for i, label in found.items() if label not in LABELS.values()]
    assert not wrong, f"{path.name}: no valid label for {', '.join(wrong[:5])}"
    return found


def macro_f1_with_interval(gold, predicted, rows):
    return {"macro_f1": macro_f1(gold, predicted),
            "macro_f1_ci95": cluster_interval(lambda i: macro_f1(gold[i], predicted[i]), rows)}


def citation_check(rows, first, second, phrases):
    """Agreement of the two members and the test of the labels the app shows, on the sentences of the key."""
    shared = [r["id"] for r in rows[:50]]
    labels = {**second, **first}
    gold = np.array([labels[r["id"]] for r in rows])
    app, rule = np.array([r["app"] for r in rows]), np.array([phrase_rule(r["text"], phrases) for r in rows])
    gap = {"mean": macro_f1(gold, app) - macro_f1(gold, rule),
           "ci95": cluster_interval(lambda i: macro_f1(gold[i], app[i]) - macro_f1(gold[i], rule[i]), rows)}
    return {"sentences": len(rows), "kappa_shared": float(cohen_kappa_score([first[i] for i in shared],
                                                                           [second[i] for i in shared])),
            "label_counts": dict(Counter(gold.tolist())),
            "summary": {"objective": macro_f1_with_interval(gold, np.array(["objective"] * len(rows)), rows),
                        "polar_phrases": macro_f1_with_interval(gold, rule, rows),
                        "app": macro_f1_with_interval(gold, app, rows)},
            "app_minus_polar_phrases": gap, "app_switches_to_polar_phrases": gap["ci95"][1] < 0}


def review_check(rows, by_hand, predicted):
    """How often the label by hand is the label of the section, and the classifier against both."""
    gold, sections = np.array([by_hand[r["id"]] for r in rows]), np.array([POLARITY[r["section"]] for r in rows])
    same = gold == sections

    def share(label, i):
        found = same[i][sections[i] == label]
        return found.mean() if len(found) else float("nan")

    return {"sentences": len(rows), "label_counts": dict(Counter(gold.tolist())),
            "same_as_section": {section: {"share": share(label, np.arange(len(rows))),
                                          "ci95": cluster_interval(lambda i, label=label: share(label, i), rows)}
                                for section, label in POLARITY.items()},
            "classifier_against_hand": macro_f1_with_interval(gold, predicted, rows),
            "classifier_against_sections": macro_f1_with_interval(sections, predicted, rows)}


def score():
    key = json.loads((SHEETS / "key.json").read_text())
    phrases = {phrase.strip().lower(): int(polarity) for phrase, polarity in rows_of(RAW / "polar_phrases.txt")}
    first, second = (read(SHEETS / f"citations_member{m}.csv") for m in (1, 2))
    predicted = classifier(split()[0]).predict([r["text"] for r in key["reviews"]])
    result = {"protocol": " ".join(__doc__.split("\n\n")[:3]).replace("\n", " "),
              "citations": citation_check(key["citations"], first, second, phrases),
              "reviews": review_check(key["reviews"], read(SHEETS / "reviews.csv"), predicted)}
    (ROOT / "artifacts/hand_labels.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    {"sheets": sheets, "score": score}[sys.argv[1]]()
