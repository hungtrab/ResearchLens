"""Labels by hand, for two checks that only people can make. We fixed this protocol before anyone labeled a sentence.
Its first version, in the commit that added this script, drew the citation sentences at random. A check of its power
on Athar's sentences showed that 250 random sentences would hold about a dozen that the app calls negative, too few to
tell the methods apart, so before any labeling we changed the draw to the strata below and added the rule on precision.
After that draw, and still before anyone labeled, we added the reading of comparisons to the guide, the rule on
agreement, what a hidden label leaves behind and the paired differences of the second part, none of which changes the
draw. Last, still before anyone labeled, we added a third method for the citation sentences, which changes neither the
draw nor the sheets. The SHA-256 of the key of the sheets, committed before any labeling, is in
artifacts/hand_label_sheets.json. The score checks it, and records whether the draw made again from the data gives the
same key.

Citation sentences of our field. The classifier of citation sentences learned from Athar's sentences of computational
linguistics, and the app shows its labels on the whole sentences of our graph. Each different whole sentence falls in
one of four strata by the label the app shows and the label of Athar's polar phrases: the app says negative, the app
says positive, the app says objective and the phrases do not, and both say objective. We draw 50, 50, 50 and 100
sentences from them at random (seed 2026). Two members label the first fifth of each stratum, 50 sentences, each on
their own, and each labels half of the rest. A label is about the sentence: positive if it speaks well of a work it
cites, negative if it points to a weakness or a failure of a work it cites, even next to praise, and objective
otherwise. A comparison or a contrast in which a cited work does worse or lacks something is negative, and one that
only states a difference is objective. On the 50 shared sentences, which hold more polar sentences than the graph
does, we report the raw agreement and Cohen's kappa of the two members, and the label of the first member then counts.
If the interval of kappa ends below 0.4, the labels are too inconsistent to change the app, and neither rule below
applies. Each sentence weighs the size of its stratum divided by the number drawn from it, so
that the scores hold for all whole sentences of our graph. We compare, once, the labels the app shows with the polar
phrases, with the classifier of the NeurIPS test of the second check, which learned from the sections of reviews of
our field instead of from labels by hand, and with always guessing objective, by weighted macro F1, and give the
weighted precision of each label of the three methods. Intervals come from 1,000 bootstrap samples drawn within each
stratum. A method beats the app if the interval of the app's F1 minus its F1 ends below zero, and the app then labels
citation sentences with it from then on, with the one of higher F1 if both beat it. The app then stops showing each
label of the method it uses whose precision has an interval that ends below 0.5. The sentences of such a label stay in
the app without a label, and the counts of labels leave them out.

Section labels of NeurIPS reviews. The test of scripts/evaluate_review_sections.py labels a sentence by its section.
One member labels 100 test sentences drawn at random from each of its three sections (seed 2026), mixed and shown
without their section, with the same three labels about what the sentence says of the reviewed paper. For each section
we report the share of its 100 sentences whose label by hand is the label of the section. Each sentence then weighs the
number of test sentences of its section divided by 100, and we give the weighted macro F1 against the labels by hand of
the classifier of that test and of its three word lists, and of the classifier against the labels of the sections.
The classifier beats a word list only if their paired difference has an interval above zero. Intervals come from
bootstrap samples drawn within each section. This is the check of one person, and the report will say so.

    uv run python -m scripts.hand_labels sheets   # writes the sheets to data/hand_labels/ and the key next to it
    uv run python -m scripts.hand_labels score    # reads the filled sheets, writes artifacts/hand_labels.json
"""
import csv
import hashlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import cohen_kappa_score, f1_score

from researchlens.citations import readable
from researchlens.reviews import word_score
from scripts.check_review_labels import split
from scripts.collect import RAW
from scripts.evaluate import hu_liu
from scripts.evaluate_citations import LABELS, classifier, phrase_rule, rows_of
from scripts.evaluate_review_sections import POLARITY, word_label

ROOT = Path(__file__).resolve().parents[1]
SHEETS, KEY = ROOT / "data/hand_labels", ROOT / "data/hand_labels_key.json"
SEAL = ROOT / "artifacts/hand_label_sheets.json"
STRATA = {"app negative": 50, "app positive": 50, "phrases polar": 50, "both objective": 100}
SHORT = {"p": "positive", "n": "negative", "o": "objective"}
GUIDE = """Write positive, negative or objective (or p, n, o) in the label column of each row, then save the sheet as
CSV under the same name, for example from Google Sheets with File, Download, Comma separated values. Label only what
the sentence says, without looking anything up, and do not talk about the sentences until both members have finished.

Citation sheets: each row is a sentence of a paper that cites other works. The label is about the sentence.
  positive   it speaks well of a work it cites: "[4] reaches the best accuracy on ..."
  negative   it points to a weakness or a failure of a work it cites, even next to praise:
             "However, [7] does not scale to large graphs." This includes a comparison or a contrast in which a
             cited work does worse or lacks something: "A outperforms [7] on every dataset.", "Unlike [5], we need
             no labels."
  objective  it only names, describes or uses the works it cites, or states a difference without judging it:
             "We use the dataset of [2].", "Unlike [5], we work on graphs." When unsure, objective.

Review sheet: each row is a sentence of a peer review. The label is about what it says of the reviewed paper.
  positive   praise: "The experiments are thorough."
  negative   criticism, a weakness or a missing part: "The baselines are weak." A question that asks for a missing
             part is negative, any other question objective.
  objective  a summary or a neutral remark: "The paper proposes a new loss for ..."
"""


def polar_phrases():
    return {phrase.strip().lower(): int(polarity) for phrase, polarity in rows_of(RAW / "polar_phrases.txt")}


def stratum(app, phrases):
    if app != "objective":
        return f"app {app}"
    return "both objective" if phrases == "objective" else "phrases polar"


def citation_sample(phrases):
    """The sentences drawn from each stratum in a mixed order, with their weight and who labels them, and the size of
    each stratum."""
    seen, pool = set(), []
    for row in map(json.loads, (ROOT / "data/citation_contexts.jsonl").open()):
        for text, app in zip(row["contexts"], row["labels"]):
            if readable(text) and text not in seen:
                seen.add(text)
                rule = phrase_rule(text, phrases)
                pool.append(dict(paper_id=row["cited"], text=text, app=app, phrases=rule, stratum=stratum(app, rule)))
    rng, drawn, sizes = random.Random(2026), [], Counter(s["stratum"] for s in pool)
    for name, n in STRATA.items():
        for j, s in enumerate(rng.sample([s for s in pool if s["stratum"] == name], n)):
            drawn.append(dict(s, weight=sizes[name] / n, who="both" if j < n // 5 else 1 + (j - n // 5) % 2))
    rng.shuffle(drawn)
    return drawn, dict(sizes)


def review_sample():
    """100 test sentences of each labeled section of the NeurIPS test, mixed, each weighing its section's size / 100."""
    rng, test, drawn = random.Random(2026), split()[1], []
    for section in POLARITY:
        rows = [r for r in test if r["section"] == section]
        drawn += [dict(r, weight=len(rows) / 100) for r in rng.sample(rows, 100)]
    rng.shuffle(drawn)
    return drawn


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, ["id", "text", "label"], extrasaction="ignore")
        writer.writeheader()
        writer.writerows(dict(r, label="") for r in rows)


def sheets():
    if SHEETS.exists() or KEY.exists():
        sys.exit("the sheets exist already; move them away to draw new ones")
    SHEETS.mkdir(parents=True)
    cites, sizes = citation_sample(polar_phrases())
    cites = [dict(r, id=f"c{i:03}") for i, r in enumerate(cites)]
    reviews = [dict(r, id=f"r{i:03}") for i, r in enumerate(review_sample())]
    for member in (1, 2):
        rows = [r for r in cites if r["who"] in ("both", member)]
        random.Random(member).shuffle(rows)
        write(SHEETS / f"citations_member{member}.csv", rows)
    write(SHEETS / "reviews.csv", reviews)
    (SHEETS / "README.txt").write_text(GUIDE)
    KEY.write_text(json.dumps({"strata": sizes, "citations": cites, "reviews": reviews}, indent=1))
    SEAL.write_text(json.dumps({"key_sha256": hashlib.sha256(KEY.read_bytes()).hexdigest(), "strata": sizes,
                                "citations": len(cites), "reviews": len(reviews)}, indent=2) + "\n")
    print(f"wrote three sheets and their guide to {SHEETS}, their key to {KEY} and its hash to {SEAL}")


def read(path):
    """The labels of a filled sheet by id. A label may be written in full or by its first letter. Only the ids and the
    labels are read, so a spreadsheet that saved the texts in another encoding does no harm."""
    with path.open(newline="", encoding="utf-8-sig", errors="replace") as f:
        found = {r["id"]: r["label"].strip().lower() for r in csv.DictReader(f)}
    found = {i: SHORT.get(label, label) for i, label in found.items()}
    wrong = [i for i, label in found.items() if label not in LABELS]
    assert not wrong, f"{path.name}: no valid label for {', '.join(wrong[:5])}"
    return found


def with_interval(score, strata):
    """A score of all rows and its 95% interval from 1,000 bootstrap samples drawn within each stratum. A sample on
    which the score is undefined is left out."""
    rng = np.random.default_rng(42)
    groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
    values = [score(np.concatenate([rng.choice(g, len(g)) for g in groups])) for _ in range(1000)]
    return {"value": float(score(np.arange(len(strata)))),
            "ci95": [float(x) for x in np.nanquantile(values, [0.025, 0.975])]}


def weighted_f1(gold, predicted, weight):
    return float(f1_score(gold, predicted, labels=LABELS, average="macro", sample_weight=weight, zero_division=0))


def precision(gold, predicted, weight, label):
    said = predicted == label
    return float(np.average(gold[said] == label, weights=weight[said])) if said.any() else float("nan")


def citation_check(rows, first, second, sections):
    """The agreement of the two members, and the labels the app shows against the polar phrases and against sections,
    the labels of the classifier that learned from the sections of NeurIPS reviews."""
    shared = [r for r in rows if r["who"] == "both"]
    a, b = (np.array([member[r["id"]] for r in shared]) for member in (first, second))
    pairs = np.array([r["stratum"] for r in shared])
    labels = {**second, **first}
    assert all(r["id"] in labels for r in rows), "the sheets lack rows of the key"
    gold = np.array([labels[r["id"]] for r in rows])
    weight, strata = np.array([r["weight"] for r in rows]), np.array([r["stratum"] for r in rows])
    methods = {"app": np.array([r["app"] for r in rows]), "phrases": np.array([r["phrases"] for r in rows]),
               "sections": np.asarray(sections), "objective": np.array(["objective"] * len(rows))}

    def f1(name):
        return lambda i: weighted_f1(gold[i], methods[name][i], weight[i])

    def precision_of(name, label):
        return with_interval(lambda i: precision(gold[i], methods[name][i], weight[i], label), strata)

    agreement = {"raw": with_interval(lambda i: np.mean(a[i] == b[i]), pairs),
                 "kappa": with_interval(lambda i: cohen_kappa_score(a[i], b[i], labels=LABELS), pairs)}
    consistent = agreement["kappa"]["ci95"][1] >= 0.4
    scores = {name: with_interval(f1(name), strata) for name in methods}
    minus = {name: with_interval(lambda i, n=name: f1("app")(i) - f1(n)(i), strata) for name in ("phrases", "sections")}
    beat = [name for name, gap in minus.items() if consistent and gap["ci95"][1] < 0]
    uses = max(beat, key=lambda name: scores[name]["value"], default="app")
    precisions = {name: {label: precision_of(name, label) for label in LABELS if (methods[name] == label).any()}
                  for name in ("app", "phrases", "sections")}
    return {"sentences": len(rows), "label_counts": dict(Counter(gold.tolist())), "agreement": agreement,
            "macro_f1": scores, "app_minus": minus, "beat_the_app": beat, "precision": precisions,
            "labels_consistent": consistent, "app_uses": uses,
            "app_hides": [label for label, p in precisions[uses].items() if consistent and p["ci95"][1] < 0.5]}


def review_predictions(rows, model):
    """The labels of the classifier of the NeurIPS test, model, and of its three word lists."""
    phrases, (positive, negative), texts = polar_phrases(), hu_liu(), [r["text"] for r in rows]
    return {"tfidf_logreg": model.predict(texts),
            "polar_phrases": np.array([phrase_rule(t, phrases) for t in texts]),
            "review_words": np.array([word_label(word_score(t)) for t in texts]),
            "hu_liu": np.array([word_label(word_score(t, positive, negative)) for t in texts])}


def review_check(rows, by_hand, predictions):
    """How often the label by hand is the label of the section, and each method against the labels by hand."""
    gold, sections = np.array([by_hand[r["id"]] for r in rows]), np.array([r["section"] for r in rows])
    of_section, weight = np.array([POLARITY[s] for s in sections]), np.array([r["weight"] for r in rows])
    same = gold == of_section

    def f1(truth, predicted):
        return lambda i: weighted_f1(truth[i], predicted[i], weight[i])

    model = predictions["tfidf_logreg"]
    minus = {name: with_interval(lambda i, p=p: f1(gold, model)(i) - f1(gold, p)(i), sections)
             for name, p in predictions.items() if name != "tfidf_logreg"}
    return {"sentences": len(rows), "label_counts": dict(Counter(gold.tolist())),
            "same_as_section": {s: with_interval(lambda i, s=s: np.mean(same[i][sections[i] == s]), sections)
                                for s in POLARITY},
            "macro_f1_against_hand": {name: with_interval(f1(gold, p), sections) for name, p in predictions.items()},
            "classifier_minus": minus, "classifier_wins": [name for name, d in minus.items() if d["ci95"][0] > 0],
            "classifier_against_sections": with_interval(f1(of_section, model), sections)}


def drawn_again(key):
    """Whether the draw, made again from the data, gives the sentences, strata, weights and members of the key."""
    cites, sizes = citation_sample(polar_phrases())
    fields = ("text", "app", "phrases", "stratum", "weight", "who")
    same_citations = [[r[f] for f in fields] for r in cites] == [[r[f] for f in fields] for r in key["citations"]]
    same_reviews = [[r["text"], r["section"]] for r in review_sample()] == [[r["text"], r["section"]]
                                                                             for r in key["reviews"]]
    return sizes == key["strata"] and same_citations and same_reviews


def score():
    if hashlib.sha256(KEY.read_bytes()).hexdigest() != json.loads(SEAL.read_text())["key_sha256"]:
        sys.exit(f"{KEY} is not the key whose hash was committed before labeling")
    key, model = json.loads(KEY.read_text()), classifier(split()[0])
    first, second = (read(SHEETS / f"citations_member{m}.csv") for m in (1, 2))
    sections = model.predict([r["text"] for r in key["citations"]])
    by_hand = read(SHEETS / "reviews.csv")
    result = {"protocol": " ".join(__doc__.split("\n\n")[:3]).replace("\n", " "), "strata": key["strata"],
              "key_is_drawn_again": drawn_again(key),
              "citations": citation_check(key["citations"], first, second, sections),
              "reviews": review_check(key["reviews"], by_hand, review_predictions(key["reviews"], model))}
    (ROOT / "artifacts/hand_labels.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    {"sheets": sheets, "score": score}[sys.argv[1]]()
