"""Opinion mining of peer reviews with weak labels: the reviewer's score stands in for an annotated opinion.

Two models read the review text. A classifier predicts critical, mixed or positive, and a regression predicts the
score itself, from 1 to 10. Both are fit on the train split of PeerRead only. A rule baseline finds the sentences
about five aspects and the opinion words in them, which the app shows as evidence."""
import re

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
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


def review_prediction(model, text, rating_model):
    """Skip interactive predictions when the review provides too little learned vocabulary."""
    if model is None:
        return None, "The review model is unavailable."
    vectorizer = model.named_steps["tfidfvectorizer"]
    words = set(vectorizer.build_tokenizer()(vectorizer.build_preprocessor()(text)))
    if len(words) < 4 or not any(word in vectorizer.vocabulary_ for word in words - ENGLISH_STOP_WORDS):
        return None, "Add a full sentence about the paper, such as its methods or results."
    if not ABOUT_A_PAPER.search(text.lower()):  # the models learned from reviews and score any text as one
        return None, "This text does not read as a review of a paper. Add a sentence about its methods or results."
    return predict(model, text, rating_model), None


# Word beginnings, so that "code" does not match "decoder".
ASPECTS = {
    "novelty": r"\b(?:novel|original|contribut|incremental)",
    "soundness": r"\b(?:theor|proof|correct|incorrect|assumption|rigor|sound)",
    "evaluation": r"\b(?:experiment|baseline|dataset|benchmark|evaluation|ablation)",
    "clarity": r"\b(?:clear|unclear|clarity|writing|written|readab|explain)",
    "reproducibility": r"\b(?:reproduc|code|implement|hyperparam|detail)",
}
# Twelve positive and twelve negative words that reviewers use. The general opinion lexicon of Hu and Liu (2004)
# does worse on the development reviews; scripts/evaluate.py compares the two.
POS = {"good", "excellent", "strong", "novel", "clear", "interesting", "convincing", "thorough", "significant",
       "impressive", "useful", "well"}
NEG = {"weak", "unclear", "limited", "missing", "poor", "incorrect", "confusing", "insufficient", "flaw", "problem",
       "lack", "lacks"}
NEGATIONS = {"no", "not", "never", "hardly", "isn", "doesn", "wasn"}
# Words a review of a paper uses: the aspect beginnings, the opinion words and the names of a paper's parts.
ABOUT_A_PAPER = re.compile("|".join(ASPECTS.values()) + r"|\b(?:" + "|".join(sorted(POS | NEG)) + r")\b"
                           + r"|\b(?:paper|method|model|approach|result|author|propos|work|algorithm|analys|submission"
                           r"|study|task|perform|accura|section|figure|table|related|cit|data|train|learn|network|label|paramet|bound"
                           r"|sampl|loss|optim|featur|metric|compar|evaluat|test|claim|clarif|discuss|limitation"
                           r"|equation|lemma|prior|baseline|literature|reader|presentation|framework|privacy)")


def polarity(score):
    return "positive" if score > 0 else "critical" if score < 0 else "mixed"


def sentences_of(text):
    return [s for s in re.split(r"(?<=[.!?])\s+|\n+", text.strip()) if s]


CUT_AFTER = ("et al.", "e.g.", "i.e.", "cf.", "vs.", "w.r.t.", "Fig.", "fig.", "Eq.", "eq.", "Sec.", "sec.")


def uncut_sentences(text):
    """The pieces of sentences_of that the splitter did not cut out of a longer sentence. It also splits inside a
    sentence, after an abbreviation such as e.g. or at a line break before a word in lower case, and the pieces on both
    sides of such a split are left out."""
    pieces = sentences_of(text)
    inside = {i for i, (piece, after) in enumerate(zip(pieces, pieces[1:] + [""]))
              if piece.endswith(CUT_AFTER) or after[:1].islower()}
    return {piece for i, piece in enumerate(pieces) if i not in inside and i - 1 not in inside}


def word_score(sentence, positive=POS, negative=NEG):
    """+1 for each positive and -1 for each negative word, with the sign flipped after a negation in the three words
    before it."""
    words = re.findall(r"[a-z]+", sentence.lower())
    score = 0
    for i, w in enumerate(words):
        s = 1 if w in positive else -1 if w in negative else 0
        if any(x in NEGATIONS for x in words[max(0, i - 3):i]):
            s = -s
        score += s
    return score


def opinion(text, positive=POS, negative=NEG):
    """Rule baseline. Each sentence that mentions an aspect gets its word score. The label is the sign of the sum over
    those sentences, which the app shows as evidence; it is not a factual verdict."""
    findings = []
    for sentence in sentences_of(text):
        score = word_score(sentence, positive, negative)
        aspects = [a for a, pattern in ASPECTS.items() if re.search(pattern, sentence, re.I)]
        if aspects:
            findings.append({"text": sentence, "aspects": aspects, "polarity": polarity(score), "score": score})
    total = sum(x["score"] for x in findings)
    return {
        "label": polarity(total),
        "score": total,
        "evidence": findings,
        "method": "Aspect keywords + polarity lexicon with three-token negation; sentence-level heuristic.",
    }
