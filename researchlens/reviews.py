"""Review opinion mining with weak labels: the reviewer's score stands in for an annotated opinion.

Two models read the review text. A classifier predicts critical, mixed or positive, and a regression predicts the
score itself, from 1 to 10. Both are fit on the train split of PeerRead only."""
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline

LABELS = ["critical", "mixed", "positive"]
RATING_ALPHAS = (0.1, 0.3, 1, 3, 10)
RATING_ALPHA = 0.3  # the lowest dev RMSE of RATING_ALPHAS; scripts/evaluate.py records the dev RMSE of each


def rating_label(rating):
    return "critical" if rating <= 4 else "positive" if rating >= 7 else "mixed"


def deduplicate(reviews):
    seen = set()
    result = []
    for r in reviews:
        key = (r["paper_id"], re.sub(r"\s+", " ", r["text"]).strip().lower())
        if key not in seen:
            seen.add(key)
            result.append(r)
    return result


def fit_text(estimator, texts, targets):
    """TF-IDF of word unigrams and bigrams, then the estimator. None when the texts have no usable words."""
    model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=40000),
                          estimator)
    for min_df in (2, 1):  # a small corpus may keep no word that appears twice
        try:
            return model.set_params(tfidfvectorizer__min_df=min_df).fit(texts, targets)
        except ValueError as exc:
            if not any(t in str(exc) for t in ("empty vocabulary", "After pruning", "max_df corresponds")):
                raise
    return None


def train_model(reviews):
    """Critical, mixed or positive from the review text."""
    train = [r for r in deduplicate(reviews) if r["split"] == "train"]
    labels = [rating_label(r["rating"]) for r in train]
    if len(set(labels)) < 2:
        return None
    classifier = LogisticRegression(C=1.0, class_weight="balanced", max_iter=1000, random_state=42)
    return fit_text(classifier, [r["text"] for r in train], labels)


def train_rating_model(reviews, alpha=RATING_ALPHA):
    """The reviewer's score from the review text, by ridge regression."""
    train = [r for r in deduplicate(reviews) if r["split"] == "train"]
    if len({r["rating"] for r in train}) < 2:
        return None
    return fit_text(Ridge(alpha=alpha), [r["text"] for r in train], [r["rating"] for r in train])


def predict(model, text, rating_model=None):
    if model is None:
        return None
    probabilities = model.predict_proba([text])[0]
    result = {"label": str(model.classes_[probabilities.argmax()]),
              "probabilities": {str(k): float(v) for k, v in zip(model.classes_, probabilities)},
              "method": "TF-IDF + logistic regression; trained on PeerRead train split; target is rating-derived "
                        "polarity."}
    if rating_model is not None:
        result["rating"] = round(min(10.0, max(1.0, float(rating_model.predict([text])[0]))), 1)
    return result
