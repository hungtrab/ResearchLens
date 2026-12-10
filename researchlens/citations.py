"""What citing papers say: the sentences in which corpus papers cite each other, from Semantic Scholar, with the labels
that scripts/evaluate_citations.py gives them, in the order in which the app shows them. They are never used to rank."""
import json
import re
import unicodedata
from collections import defaultdict

LABELS = ("positive", "negative", "objective")
# A citation marker such as [27], [Kipf and Welling, 2016] or (Kipf & Welling, 2017), or one cut off at either end
CITATION = re.compile(r"\[[^\]]*\]|\([^()]*\d{4}[a-z]?\)")
MARKER = re.compile(CITATION.pattern + r"|\([^()]*$|^[^()]*\d{4}[a-z]?\)")
# Starts with a capital letter or a citation marker and ends with a full stop, a question mark or an exclamation mark
WHOLE = re.compile(r"(?:[A-Z\[]|\([A-Z]).*[.?!][\"'”’)\]]*", re.S)
# Abbreviations at which Semantic Scholar sometimes cuts a sentence, as in "we use the splits from (Yang et al."
ABBREVIATIONS = ("et al.", "e.g.", "i.e.", "Fig.", "Eq.", "Sec.")
# Short words that almost every English sentence has and rows of tables lack
SHORT = {"the", "a", "an", "of", "to", "in", "on", "at", "by", "for", "with", "from", "into", "over", "between", "as",
         "is", "are", "was", "were", "be", "been", "has", "have", "had", "can", "and", "or", "but", "not", "than", "such",
         "that", "this", "these", "which", "it", "its", "their", "our", "we", "they"}


def words(text):
    """The words of a text without accents, so that Veličković matches Velickovic."""
    return re.findall(r"[A-Za-z]+", unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode())


def cells(text):
    """How often two citation markers have only bare terms between them, as the cells of a table have in
    "GCMC [8] user-item GCN weight sharing among relations NGCF [181] user-item GCN"."""
    spans = [m.span() for m in CITATION.finditer(text)]
    gaps = (text[end:start] for (_, end), (start, _) in zip(spans, spans[1:]))
    return sum(bool(re.fullmatch(r"(\s+[\w+-]+)+\s+", gap)) and not SHORT & set(gap.lower().split()) for gap in gaps)


def readable(text):
    """A whole sentence, not one cut off at either end, a list of references or a row of a table. It starts with a
    capital letter or a citation marker, ends with a full stop but not on an abbreviation, and closes every parenthesis
    and bracket. Outside its citation markers it has at least six words, at least a third of them in lower case, unlike
    "Social DifNet [198] SIGIR 2019 GraphRec [43] WWW 2019.", and a short word in lower case or first, unlike
    "SR-GNN [203] directed graph gated GNN.". Its markers have bare terms between them fewer than three times."""
    text = text.strip()
    whole = (WHOLE.fullmatch(text) and not text.endswith(ABBREVIATIONS)
             and text.count("(") == text.count(")") and text.count("[") == text.count("]"))
    found = words(MARKER.sub(" ", text))
    lower = [w for w in found if w.islower()]
    return (bool(whole) and len(found) >= 6 and 3 * len(lower) >= len(found)
            and bool(SHORT & {found[0].lower(), *lower}) and cells(text) < 3)


def sentence(citing, text, label, confidence, surname):
    """A sentence of a citing paper about a paper whose first author has this last name, with what telling needs."""
    return dict(paper_id=citing, text=text, label=label, confidence=confidence, readable=readable(text),
                names_author=surname in (w.lower() for w in words(text)))


def telling(s):
    """The order in which the app shows the sentences that cite a paper. Whole sentences come first. A label belongs to
    the sentence, not to the paper it cites, so then come the sentences that name the first author of the paper, since
    they speak of it by name. Then come the labels the classifier is surest of, since its positive and negative labels are much less
    reliable than its objective ones."""
    return not s["readable"], not s["names_author"], -(s["confidence"] or 0)


def load(path, papers):
    """The sentences about each cited paper, in the order of telling. Two versions of a citing paper can repeat a
    sentence with other citation markers, so a link keeps one sentence for each beginning of 60 letters outside them."""
    said = defaultdict(list)
    rows = map(json.loads, path.read_text().splitlines()) if path.exists() else []
    for row in rows:
        if row["cited"] not in papers:  # the corpus was collected again after the sentences
            continue
        unlabeled = [None] * len(row["contexts"])
        labels, confidence = row.get("labels") or unlabeled, row.get("confidence") or unlabeled
        authors = papers[row["cited"]].get("authors") or [""]
        surname = (words(authors[0]) or [""])[-1].lower()  # the last word of the name of the first author
        once = {}
        for text, label, c in zip(row["contexts"], labels, confidence):
            beginning = "".join(words(MARKER.sub(" ", text))).lower()[:60]
            once.setdefault(beginning, sentence(row["citing"], text, label, c, surname))
        said[row["cited"]] += once.values()
    for sentences in said.values():
        sentences.sort(key=telling)
    return said
