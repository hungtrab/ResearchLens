"""What citing papers say: the sentences in which corpus papers cite each other, from Semantic Scholar, with the labels
that scripts/evaluate_citations.py gives them, in the order in which the app shows them. They are never used to rank."""
import json
import re
import unicodedata
from collections import defaultdict

LABELS = ("positive", "negative", "objective")
# A citation marker such as [27], [Kipf and Welling, 2016] or (Kipf & Welling, 2017), or one cut off at either end
MARKER = re.compile(r"\[[^\]]*\]|\([^()]*\d{4}[a-z]?\)|\([^()]*$|^[^()]*\d{4}[a-z]?\)")


def words(text):
    """The words of a text in lower case and without accents, so that Veličković matches Velickovic."""
    return re.findall(r"[a-z]+", unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode().lower())


def sentence(citing, text, label, confidence, surname):
    """A sentence of a citing paper about a paper whose first author has this last name, with what telling needs."""
    return dict(paper_id=citing, text=text, label=label, confidence=confidence,
                names_author=surname in words(text), listing=len(words(MARKER.sub(" ", text))) < 6)


def telling(s):
    """The order in which the app shows the sentences that cite a paper. A label belongs to the whole sentence, so the
    sentences that name the first author of the paper come first, since they speak of it by name. Then come the labels
    the classifier is surest of, since its positive and negative labels are much less reliable than its objective ones.
    Lists of references, with fewer than six words outside their citation markers, come last."""
    return s["listing"], not s["names_author"], -(s["confidence"] or 0)


def load(path, papers):
    """The sentences about each cited paper, in the order of telling. Two versions of a citing paper can repeat a
    sentence with other citation markers, so a link keeps one sentence for each beginning of 60 letters outside them."""
    said = defaultdict(list)
    rows = map(json.loads, path.read_text().splitlines()) if path.exists() else []
    for row in rows:
        unlabeled = [None] * len(row["contexts"])
        labels, confidence = row.get("labels") or unlabeled, row.get("confidence") or unlabeled
        authors = papers[row["cited"]].get("authors") or [""]
        surname = (words(authors[0]) or [""])[-1]  # the last word of the name of the first author
        once = {}
        for text, label, c in zip(row["contexts"], labels, confidence):
            beginning = "".join(words(MARKER.sub(" ", text)))[:60]
            once.setdefault(beginning, sentence(row["citing"], text, label, c, surname))
        said[row["cited"]] += once.values()
    for sentences in said.values():
        sentences.sort(key=telling)
    return said
