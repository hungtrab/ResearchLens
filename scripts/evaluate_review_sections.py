"""Opinion mining on review sentences of our own field, labeled by the section of the review that holds them.

We fixed this protocol in the commit that added this script, before the crawl that it reads. To write it we fetched
60 pages, to see their format and how many sentences each section holds, and ran no method on them. The reviews are
those of NeurIPS 2020 that scripts/crawl_neurips_reviews.py collects. A sentence is a piece of a section that the
splitter of the review rules separates, with at least five words. Its label is the section it is in, which the
reviewer chose, not an annotation of ours: Summary and Contributions gives objective, Strengths positive and
Weaknesses negative, and Correctness gives soundness, Clarity clarity and Relation to Prior Work novelty.
Reproducibility mostly holds one word answers, so we leave it out. A random fifth of the papers (seed 42) is the test
set, every number is on its sentences, and the test runs once.

Polarity. The classifier of the reviews and the citation sentences, TF-IDF of words and word pairs and a logistic
regression with balanced class weights and C = 1, learns from the sentences of the three sections in the other
papers. We compare it with always guessing the most common label of those sentences and with three word lists:
Athar's 82 polar phrases, and our 24 review words and the lexicon of Hu and Liu with the negation rule of the review
rules. A word list labels a sentence positive when its score is above zero, negative when it is below and objective
otherwise. The metric is macro F1 with a 95% bootstrap interval over the test papers, and the classifier beats a word
list when the interval of their difference lies above zero.

Aspects. The aspect rules mark a sentence with each aspect whose word beginnings it holds. On the test sentences of
the three aspect sections we give, for each aspect, the precision, the recall and the balanced accuracy, the mean of
the recall and of the share of the other sentences left unmarked, with a 95% bootstrap interval over the test papers.
Chance gives 0.5, and the rules beat chance on an aspect when its interval lies above 0.5.

Use in the app. If the classifier beats all three word lists, it is fit again on the sentences of all papers and
labels the aspect sentences of the PeerRead reviews, and the paper view shows each label next to its sentence.
Otherwise review sentences keep only their aspects. The paper view also shows the Strengths and Weaknesses of the reviews of a corpus paper whose title these
proceedings list.

    uv run python -m scripts.evaluate_review_sections
"""
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from researchlens.reviews import ASPECTS, sentences_of, word_score
from scripts.collect import RAW
from scripts.evaluate import cluster_interval, hu_liu
from scripts.evaluate_citations import LABELS, classifier, macro_f1, phrase_rule, rows_of

ROOT = Path(__file__).resolve().parents[1]
POLARITY = {"Summary and Contributions": "objective", "Strengths": "positive", "Weaknesses": "negative"}
ASPECT = {"Correctness": "soundness", "Clarity": "clarity", "Relation to Prior Work": "novelty"}


def sentences(papers):
    """Every sentence of at least five words in a labeled section, with its section and paper."""
    return [dict(paper_id=paper["hash"], section=name, text=sentence)
            for paper in papers for review in paper["reviews"] for name, text in review.items()
            if name in POLARITY or name in ASPECT
            for sentence in sentences_of(text) if len(re.findall(r"[A-Za-z]+", sentence)) >= 5]


def word_label(score):
    return "positive" if score > 0 else "negative" if score < 0 else "objective"


def polarity_test(train, test):
    train = [dict(r, label=POLARITY[r["section"]]) for r in train if r["section"] in POLARITY]
    test = [dict(r, label=POLARITY[r["section"]]) for r in test if r["section"] in POLARITY]
    phrases = {phrase.strip().lower(): int(polarity) for phrase, polarity in rows_of(RAW / "polar_phrases.txt")}
    positive, negative = hu_liu()
    word_lists = {"polar_phrases": lambda text: phrase_rule(text, phrases),
                  "review_words": lambda text: word_label(word_score(text)),
                  "hu_liu": lambda text: word_label(word_score(text, positive, negative))}
    gold = np.array([r["label"] for r in test])
    majority = Counter(r["label"] for r in train).most_common(1)[0][0]
    predictions = {"majority": np.array([majority] * len(test)),
                   **{name: np.array([rule(r["text"]) for r in test]) for name, rule in word_lists.items()},
                   "tfidf_logreg": classifier(train).predict([r["text"] for r in test])}
    summary = {name: {"macro_f1": macro_f1(gold, p), "accuracy": float(accuracy_score(gold, p)),
                      "macro_f1_ci95": cluster_interval(lambda i, p=p: macro_f1(gold[i], p[i]), test),
                      "f1": dict(zip(LABELS, f1_score(gold, p, labels=LABELS, average=None, zero_division=0).tolist()))}
               for name, p in predictions.items()}
    model = predictions["tfidf_logreg"]
    differences = {name: {"mean": macro_f1(gold, model) - macro_f1(gold, p),
                          "ci95": cluster_interval(lambda i, p=p: macro_f1(gold[i], model[i]) - macro_f1(gold[i], p[i]),
                                                   test)}
                   for name, p in predictions.items() if name in word_lists}
    return {"sentences": {"train": len(train), "test": len(test)}, "test_label_counts": dict(Counter(gold.tolist())),
            "summary": summary, "tfidf_logreg_minus": differences,
            "classifier_wins": all(d["ci95"][0] > 0 for d in differences.values())}


def aspect_test(test):
    rows = [r for r in test if r["section"] in ASPECT]
    result = {}
    for section, aspect in ASPECT.items():
        own = np.array([r["section"] == section for r in rows])
        marked = np.array([bool(re.search(ASPECTS[aspect], r["text"], re.I)) for r in rows])

        def balanced(i):
            return float((marked[i][own[i]].mean() + (~marked[i][~own[i]]).mean()) / 2)

        everything = np.arange(len(rows))
        result[aspect] = {"section": section, "sentences": int(own.sum()), "marked": int(marked.sum()),
                          "precision": float((marked & own).sum() / max(marked.sum(), 1)),
                          "recall": float((marked & own).sum() / own.sum()),
                          "balanced_accuracy": balanced(everything),
                          "balanced_accuracy_ci95": cluster_interval(balanced, rows)}
    return {"sentences": len(rows), "aspects": result,
            "rules_beat_chance": [a for a, r in result.items() if r["balanced_accuracy_ci95"][0] > 0.5]}


def label_peerread(model):
    """The label of each aspect sentence of the PeerRead reviews, by review, for the paper view."""
    labels = {}
    for review in map(json.loads, (ROOT / "data/reviews.jsonl").open()):
        found = [s for s in sentences_of(review["text"]) if any(re.search(p, s, re.I) for p in ASPECTS.values())]
        if found:
            labels[review["id"]] = dict(zip(found, model.predict(found).tolist()))
    (ROOT / "data/review_sentence_labels.json").write_text(json.dumps(labels, ensure_ascii=False, indent=1) + "\n")


def main():
    papers = [json.loads(line) for line in (ROOT / "data/neurips_reviews.jsonl").open()]
    held_out = set(random.Random(42).sample(sorted(p["hash"] for p in papers), len(papers) // 5))
    rows = sentences(papers)
    train = [r for r in rows if r["paper_id"] not in held_out]
    test = [r for r in rows if r["paper_id"] in held_out]
    result = {"protocol": " ".join(__doc__.split("\n\n")[1:5]).replace("\n", " "),
              "papers": {"train": len(papers) - len(held_out), "test": len(held_out)},
              "reviews": sum(len(p["reviews"]) for p in papers),
              "section_sentences": dict(Counter(r["section"] for r in rows)),
              "polarity": polarity_test(train, test), "aspects": aspect_test(test)}
    if result["polarity"]["classifier_wins"]:
        label_peerread(classifier([dict(r, label=POLARITY[r["section"]]) for r in rows if r["section"] in POLARITY]))
    (ROOT / "artifacts/review_sections.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
