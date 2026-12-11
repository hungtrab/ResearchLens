"""arXiv metadata shared by the snapshot crawler and live title search."""

import re
import threading
import time
import xml.etree.ElementTree as ET

import httpx
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from researchlens.sources import SourceUnavailable

API = "https://export.arxiv.org/api/query"
ATOM = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
ID = re.compile(r"(?:\d{4}\.\d{4,5}|[a-z][a-z.-]*/\d{7})", re.I)
VERSION = re.compile(r"v\d+$", re.I)
INTERVAL = 3.1
CACHE_SECONDS = 300


def entries(feed):
    for entry in ET.fromstring(feed).findall("a:entry", ATOM):
        arxiv_id = VERSION.sub("", entry.findtext("a:id", "", ATOM).rsplit("/abs/", 1)[-1])
        category = entry.find("arxiv:primary_category", ATOM)
        yield {
            "arxiv_id": arxiv_id,
            "title": " ".join(entry.findtext("a:title", "", ATOM).split()),
            "abstract": " ".join(entry.findtext("a:summary", "", ATOM).split()),
            "authors": [a.findtext("a:name", "", ATOM) for a in entry.findall("a:author", ATOM)],
            "primary_category": category.get("term") if category is not None else None,
            "categories": [c.get("term") for c in entry.findall("a:category", ATOM)],
            "published": entry.findtext("a:published", "", ATOM)[:10],
            "abs_url": f"https://arxiv.org/abs/{arxiv_id}",
            "pdf_url": f"https://arxiv.org/pdf/{arxiv_id}",
        }


def paper_id(arxiv_id):
    return "arxiv-" + arxiv_id.replace("/", "-").lower()


def to_paper(entry):
    arxiv_id = entry["arxiv_id"]
    return dict(id=paper_id(arxiv_id), title=entry["title"], abstract=entry["abstract"],
                authors=entry["authors"], year=int(entry["published"][:4]), venue="arXiv",
                doi=f"https://doi.org/10.48550/arXiv.{arxiv_id}", url=entry["abs_url"],
                pdf_url=entry["pdf_url"], open_access=True, topics=entry["categories"],
                collection_topic="arXiv", citations=0, references=[], source="arXiv")


class Arxiv:
    """A small per-process cache and one request at a time, with at least three seconds between requests."""

    def __init__(self):
        self.lock = threading.Lock()
        self.cache = {}
        self.next_request = 0.0

    def query(self, params):
        key = tuple(sorted(params.items()))
        with self.lock:
            cached = self.cache.get(key)
            if cached and time.monotonic() - cached[0] < CACHE_SECONDS:
                return cached[1]
            wait = self.next_request - time.monotonic()
            if wait > INTERVAL:
                raise SourceUnavailable("arXiv is busy. Try again shortly.")
            if wait > 0:
                time.sleep(wait)
            try:
                response = httpx.get(API, params=params, timeout=10,
                                     headers={"User-Agent": "ResearchLens/2.0 (academic paper discovery)"})
                if response.status_code == 429:
                    self.next_request = time.monotonic() + 60
                response.raise_for_status()
                root = ET.fromstring(response.content)
                total = int(root.findtext("{http://a9.com/-/spec/opensearch/1.1/}totalResults", "0"))
                records = [to_paper(entry) for entry in entries(response.content)
                           if ID.fullmatch(entry["arxiv_id"]) and entry["published"][:4].isdigit() and entry["title"]]
            except (httpx.HTTPError, ET.ParseError, ValueError) as exc:
                raise SourceUnavailable("arXiv is unavailable right now. Try again shortly.") from exc
            finally:
                self.next_request = max(self.next_request, time.monotonic() + INTERVAL)
            if len(self.cache) >= 96:
                self.cache.pop(next(iter(self.cache)))
            self.cache[key] = (time.monotonic(), (records, total))
            return records, total

    def search(self, query, year_min=None, year_max=None, offset=0, limit=20):
        direct = re.sub(r"^(?:https?://arxiv\.org/(?:abs|pdf)/|(?:https?://doi\.org/)?10\.48550/arxiv\.|arxiv:)",
                        "", query.strip(), flags=re.I)
        direct = VERSION.sub("", direct.removesuffix(".pdf"))
        if ID.fullmatch(direct):
            rows, _ = self.query({"id_list": direct})
            rows = [row for row in rows if (year_min or 1800) <= row["year"] <= (year_max or 2100)]
            return rows[offset:offset + limit], len(rows)

        words = re.findall(r"[^\W_]+", query.casefold())
        terms = [word for word in words if word not in ENGLISH_STOP_WORDS]
        if not terms:
            return [], 0
        phrase = " ".join(words)
        # Prefixes keep typed fragments such as "distill" useful, while requiring all title terms.
        prefixes = " AND ".join(f"ti:{word}*" if len(word) >= 4 else f"ti:{word}" for word in terms)
        search = f'(ti:"{phrase}" OR ({prefixes}))'
        if year_min is not None or year_max is not None:
            search += f" AND submittedDate:[{year_min or 1800}01010000 TO {year_max or 2100}12312359]"
        return self.query({"search_query": search, "start": offset, "max_results": limit})

    def paper(self, pid):
        candidate = pid.removeprefix("arxiv-")
        if not ID.fullmatch(candidate):
            candidate = candidate.rsplit("-", 1)
            candidate = "/".join(candidate)
        if not ID.fullmatch(candidate) or paper_id(candidate) != pid:
            return None
        records, _ = self.query({"id_list": candidate})
        return next((p for p in records if p["id"] == pid), None)
