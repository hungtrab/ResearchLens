"""Checks of the review sentence labels, added after the test of scripts/evaluate_review_sections.py had run once under
its protocol. Nothing here was fixed in advance, and nothing here changes the app.

Transfer to ICLR 2017. The classifier learned from NeurIPS 2020 sentences, and the app shows its labels on the aspect
sentences of the PeerRead reviews. PeerRead scores originality, soundness and clarity from 1 to 5 in some of them. As in
aspect_eval of scripts/evaluate.py, the sentences of a review about one aspect vote with their sign, once from the word
rules and once from the classifier's labels, and the balanced accuracy over the reviews scored low (1 or 2) or high
(4 or 5) has chance 0.5. Each review also gets the share of its aspect sentences that are positive minus the share that
are negative, set against the reviewer's score from 1 to 10 with a Spearman correlation.

Questions. A question under Weaknesses takes its negative label from the section, not from what it says. We count the
test sentences of each section that end with a question mark, and score the classifier of the test again, trained on
the same sentences, on the test sentences that are not questions.

Intervals come from 1,000 bootstrap samples of papers.

    uv run python -m scripts.check_review_labels
"""
import json
import random
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

from researchlens.reviews import deduplicate, opinion
from scripts.evaluate import ASPECT_SCORES, cluster_interval
from scripts.evaluate_citations import classifier, macro_f1
from scripts.evaluate_review_sections import POLARITY, sentences

ROOT = Path(__file__).resolve().parents[1]
SIGN = {"positive": 1, "negative": -1, "objective": 0}


def balanced_accuracy(high, sign):
    """Mean of the share of high reviews with a positive sign and of low reviews with a negative one, over the reviews
    with a sign. A bootstrap sample without a low or a high review has none."""
    up, down = sign[(sign != 0) & high], sign[(sign != 0) & ~high]
    return float(((up > 0).mean() + (down < 0).mean()) / 2) if len(up) and len(down) else float("nan")


def aspect_scores(reviews, labels):
    result = {}
    for aspect, key in ASPECT_SCORES.items():
        rows = [r for r in reviews if r["aspect_scores"].get(key, 3) != 3]
        high = np.array([r["aspect_scores"][key] >= 4 for r in rows])
        votes = [[e for e in opinion(r["text"])["evidence"] if aspect in e["aspects"]] for r in rows]
        signs = {"word_rules": np.array([np.sign(sum(e["score"] for e in v)) for v in votes]),
                 "classifier": np.array([np.sign(sum(SIGN[labels[r["id"]][e["text"]]] for e in v))
                                         for r, v in zip(rows, votes)])}
        result[aspect] = {"peerread_aspect": key, "reviews_low_or_high": len(rows)}
        for name, sign in signs.items():
            result[aspect][name] = {
                "low": int(((sign != 0) & ~high).sum()), "high": int(((sign != 0) & high).sum()),
                "balanced_accuracy": balanced_accuracy(high, sign),
                "balanced_accuracy_ci95": cluster_interval(lambda i, s=sign: balanced_accuracy(high[i], s[i]), rows)}
    return result


def overall_score(reviews, labels):
    rows, shares = [], {"word_rules": [], "classifier": []}
    for r in reviews:
        evidence = opinion(r["text"])["evidence"]
        if evidence:
            rows.append(r)
            shares["word_rules"].append(np.mean([np.sign(e["score"]) for e in evidence]))
            shares["classifier"].append(np.mean([SIGN[labels[r["id"]][e["text"]]] for e in evidence]))
    rating = np.array([r["rating"] for r in rows])
    shares = {name: np.array(values) for name, values in shares.items()}

    def rho(name, i):
        return float(spearmanr(shares[name][i], rating[i]).correlation)

    everything = np.arange(len(rows))
    return {"reviews": len(rows),
            **{name: {"spearman": rho(name, everything),
                      "spearman_ci95": cluster_interval(lambda i, n=name: rho(n, i), rows)} for name in shares},
            "classifier_minus_word_rules": {
                "mean": rho("classifier", everything) - rho("word_rules", everything),
                "ci95": cluster_interval(lambda i: rho("classifier", i) - rho("word_rules", i), rows)}}


def split():
    """The training and test sentences of the three labeled sections, split by paper as in the test."""
    papers = [json.loads(line) for line in (ROOT / "data/neurips_reviews.jsonl").open()]
    held_out = set(random.Random(42).sample(sorted(p["hash"] for p in papers), len(papers) // 5))
    rows = [dict(r, label=POLARITY[r["section"]]) for r in sentences(papers) if r["section"] in POLARITY]
    return [r for r in rows if r["paper_id"] not in held_out], [r for r in rows if r["paper_id"] in held_out]


def questions(tested):
    """The share of questions in each section of the test, and the classifier without them."""
    train, test = split()
    gold = np.array([r["label"] for r in test])
    predicted = classifier(train).predict([r["text"] for r in test])
    assert np.isclose(macro_f1(gold, predicted), tested["polarity"]["summary"]["tfidf_logreg"]["macro_f1"])
    asks = np.array([r["text"].rstrip().endswith("?") for r in test])
    statements = [r for r, a in zip(test, asks) if not a]
    gold, predicted = gold[~asks], predicted[~asks]
    return {"share_by_section": {section: float(np.mean([a for r, a in zip(test, asks) if r["section"] == section]))
                                 for section in POLARITY},
            "test_sentences": len(test), "questions": int(asks.sum()),
            "macro_f1_without_questions": macro_f1(gold, predicted),
            "macro_f1_without_questions_ci95": cluster_interval(lambda i: macro_f1(gold[i], predicted[i]), statements)}


def main():
    reviews = deduplicate([json.loads(line) for line in (ROOT / "data/reviews.jsonl").open() if line.strip()])
    labels = json.loads((ROOT / "data/review_sentence_labels.json").read_text())
    tested = json.loads((ROOT / "artifacts/review_sections.json").read_text())
    result = {"protocol": " ".join(__doc__.split("\n\n")[:4]).replace("\n", " "),
              "aspect_scores": aspect_scores(reviews, labels), "overall_score": overall_score(reviews, labels),
              "questions": questions(tested)}
    stored = json.loads((ROOT / "artifacts/results.json").read_text())["opinion"]["aspect_scores"]["aspects"]
    assert all(np.isclose(result["aspect_scores"][a]["word_rules"]["balanced_accuracy"], s["balanced_accuracy"])
               for a, s in stored.items())
    (ROOT / "artifacts/review_label_check.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
