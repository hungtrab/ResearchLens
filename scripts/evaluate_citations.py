"""The sentiment of citation sentences: whether a citing paper speaks well, badly or neutrally of a paper it cites.

We fixed this protocol in the commit that added this script, before training any model on Athar's corpus. The
sentences about a random fifth of the cited papers (seed 42) are held out, so that no cited paper is on both sides.
The classifier is the one we use for the reviews, TF-IDF of words and word pairs and a logistic regression with
balanced class weights and C = 1, trained on the other sentences. On the held out sentences we compare it once with
always guessing the most common label and with the 82 polar phrases of Athar: a sentence with more positive than
negative phrases is positive, with more negative phrases negative, and objective otherwise. We report macro F1 with
95% bootstrap intervals over the held out cited papers. Then the classifier is fit on all 8,736 sentences and labels
the citation sentences of our graph, which the app shows next to a suggestion.

    uv run python -m scripts.evaluate_citations
"""
import json
import random
import re
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from researchlens.evaluation import TEST_FILES
from researchlens.reviews import fit_text
from scripts.collect import RAW
from scripts.evaluate import cluster_interval

ROOT = Path(__file__).resolve().parents[1]
LABELS = ["negative", "objective", "positive"]
NAMES = {"n": "negative", "o": "objective", "p": "positive"}


def rows_of(path):
    """The data lines of a tab separated file whose comment lines start with #."""
    lines = path.read_text(encoding="utf8", errors="replace").splitlines()
    return [line.split("\t") for line in lines if line.strip() and not line.startswith("#")]


def athar():
    return [{"citing": citing, "cited": cited, "label": NAMES[label], "text": text.strip().strip('"')}
            for citing, cited, label, text in rows_of(RAW / "citation_sentiment_corpus.txt")]


def phrase_rule(text, phrases):
    score = sum(polarity * len(re.findall(rf"\b{re.escape(phrase)}\b", text.lower()))
                for phrase, polarity in phrases.items())
    return "positive" if score > 0 else "negative" if score < 0 else "objective"


def classifier(rows):
    return fit_text(LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42),
                    [r["text"] for r in rows], [r["label"] for r in rows])


def macro_f1(gold, predicted):
    return float(f1_score(gold, predicted, labels=LABELS, average="macro", zero_division=0))


def held_out_test(rows, phrases):
    cited = sorted({r["cited"] for r in rows})
    held_out = set(random.Random(42).sample(cited, len(cited) // 5))
    train = [r for r in rows if r["cited"] not in held_out]
    test = [dict(r, paper_id=r["cited"]) for r in rows if r["cited"] in held_out]
    gold = np.array([r["label"] for r in test])
    majority = Counter(r["label"] for r in train).most_common(1)[0][0]
    predictions = {"majority": np.array([majority] * len(test)),
                   "polar_phrases": np.array([phrase_rule(r["text"], phrases) for r in test]),
                   "tfidf_logreg": classifier(train).predict([r["text"] for r in test])}
    summary = {name: {"macro_f1": macro_f1(gold, p), "accuracy": float(accuracy_score(gold, p)),
                      "macro_f1_ci95": cluster_interval(lambda i, p=p: macro_f1(gold[i], p[i]), test),
                      "f1": dict(zip(LABELS, f1_score(gold, p, labels=LABELS, average=None, zero_division=0).tolist()))}
               for name, p in predictions.items()}
    a, b = predictions["tfidf_logreg"], predictions["polar_phrases"]
    gap = {"mean": macro_f1(gold, a) - macro_f1(gold, b),
           "ci95": cluster_interval(lambda i: macro_f1(gold[i], a[i]) - macro_f1(gold[i], b[i]), test)}
    return {"cited_papers": {"train": len(cited) - len(held_out), "test": len(held_out)},
            "sentences": {"train": len(train), "test": len(test)},
            "test_label_counts": dict(Counter(gold.tolist())), "summary": summary,
            "tfidf_logreg_minus_polar_phrases": gap}


def label_corpus(model):
    """Labels every citation sentence of data/citation_contexts.jsonl and writes the labels back next to the
    sentences, with the probability the classifier gives each label, so that the app can show the surest first."""
    path = ROOT / "data/citation_contexts.jsonl"
    rows = [json.loads(line) for line in path.open()]
    for row in rows:
        probability = model.predict_proba(row["contexts"])
        row["labels"] = model.classes_[probability.argmax(axis=1)].tolist()
        row["confidence"] = probability.max(axis=1).round(3).tolist()
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    return rows


def reach(rows, papers):
    """How much of the corpus and of the suggestions of learning to rank in the three tests have citation sentences."""
    labels = {}
    for row in rows:
        labels.setdefault(row["cited"], []).extend(row["labels"])
    ids = {p["id"] for p in papers}
    links = {(p["id"], r) for p in papers for r in ids.intersection(p.get("references") or [])}
    cited = {cited for _, cited in links}
    suggestions = [pid for name in TEST_FILES for task in json.loads((ROOT / "artifacts" / name).read_text())[
        "observations"] for pid in task["methods"]["ltr"]["top10"]]
    sentences = Counter(label for values in labels.values() for label in values)
    cited_by_sentence = Counter((row["citing"], text) for row in rows for text in row["contexts"])
    return {"links": len(links), "links_with_sentences": len(rows),
            "cited_papers": len(cited), "cited_papers_with_sentences": len(labels),
            "sentences": sum(sentences.values()), "sentence_labels": dict(sentences),
            # A label belongs to a sentence, and the same sentence of a citing paper may cite several corpus papers.
            "polar_sentences_citing_other_corpus_papers": sum(
                label != "objective" and cited_by_sentence[row["citing"], text] > 1
                for row in rows for text, label in zip(row["contexts"], row["labels"])),
            "suggestions": len(suggestions),
            "suggestions_with_sentences": sum(pid in labels for pid in suggestions),
            "suggestions_with_polar_sentences": sum(any(x != "objective" for x in labels.get(pid, []))
                                                    for pid in suggestions)}


def main():
    rows = athar()
    phrases = {phrase.strip().lower(): int(polarity) for phrase, polarity in rows_of(RAW / "polar_phrases.txt")}
    result = {"protocol": __doc__.split("\n\n")[1].replace("\n", " "), "sentences": len(rows),
              "label_counts": dict(Counter(r["label"] for r in rows)), "polar_phrases": len(phrases),
              "held_out": held_out_test(rows, phrases)}
    corpus = label_corpus(classifier(rows))
    result["corpus"] = reach(corpus, [json.loads(line) for line in (ROOT / "data/papers.jsonl").open()])
    (ROOT / "artifacts/citation_sentiment.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
