"""Crawl the arXiv API for papers of the snapshot.

Two groups of papers are searched by title: every paper without an abstract (the gap the crawl can fill) and every
paper whose arXiv ID OpenAlex already gives (the check set, where the right answer is known). A search result
matches a paper when the titles agree after dropping case and punctuation and the two author lists share an
author, compared by first initial and surname. Responses are cached in data/raw/arxiv. Requests are five seconds apart (the arXiv API asks for at least
three), and the crawler waits five minutes whenever arXiv answers that it is busy.

    uv run python scripts/crawl_arxiv.py
"""
import hashlib
import json
import re
import time
import xml.etree.ElementTree as ET
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/raw/arxiv"
API = "https://export.arxiv.org/api/query"
ATOM = {"a": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
DELAY = 5
KNOWN_ID = re.compile(r"(?:arxiv\.org/(?:abs|pdf)/|10\.48550/arxiv\.)(\d{4}\.\d{4,5})", re.I)


def title_key(title):
    return re.sub(r"\W+", "", title.casefold())


def people(authors):
    """First initial and surname of each author: "Keyulu Xu" and "K. Xu" both give "k xu"."""
    return {f"{parts[0][0]} {parts[-1]}".casefold() for parts in (name.replace(".", " ").split() for name in authors)
            if parts}


def known_arxiv_id(paper):
    for field in ("doi", "url", "pdf_url"):
        found = KNOWN_ID.search(str(paper.get(field) or ""))
        if found:
            return found.group(1)
    return None


def fetch(title):
    """The arXiv Atom feed for a title search, from the cache when this title was searched before."""
    path = CACHE / (hashlib.sha256(title_key(title).encode()).hexdigest()[:20] + ".xml")
    if path.exists():
        return path.read_text(), False
    query = 'ti:"' + " ".join(re.findall(r"[A-Za-z0-9]+", title)) + '"'
    for attempt in range(6):
        response = httpx.get(API, params={"search_query": query, "max_results": 10}, timeout=60,
                             headers={"User-Agent": "ResearchLens/2.0 (course project)"})
        time.sleep(DELAY)
        if response.status_code not in (429, 500, 502, 503, 504):
            break
        time.sleep(300)
    response.raise_for_status()
    path.write_text(response.text)
    return response.text, True


def entries(feed):
    for entry in ET.fromstring(feed).findall("a:entry", ATOM):
        arxiv_id = re.sub(r"v\d+$", "", entry.findtext("a:id", "", ATOM).rsplit("/abs/", 1)[-1])
        yield {
            "arxiv_id": arxiv_id,
            "title": " ".join(entry.findtext("a:title", "", ATOM).split()),
            "abstract": " ".join(entry.findtext("a:summary", "", ATOM).split()),
            "authors": [a.findtext("a:name", "", ATOM) for a in entry.findall("a:author", ATOM)],
            "primary_category": entry.find("arxiv:primary_category", ATOM).get("term"),
            "categories": [c.get("term") for c in entry.findall("a:category", ATOM)],
            "published": entry.findtext("a:published", "", ATOM)[:10],
            "abs_url": f"https://arxiv.org/abs/{arxiv_id}",
            "pdf_url": f"https://arxiv.org/pdf/{arxiv_id}",
        }


def match(paper, results):
    """The first result with the same title and an author in common, or None."""
    key, authors = title_key(paper["title"]), people(paper["authors"])
    for result in results:
        if title_key(result["title"]) == key and authors & people(result["authors"]):
            return result
    return None


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    papers = [json.loads(line) for line in (ROOT / "data/papers.jsonl").open() if line.strip()]
    known = {p["id"]: known_arxiv_id(p) for p in papers if known_arxiv_id(p)}
    missing = {p["id"] for p in papers if not (p.get("abstract") or "").strip()}
    targets = [p for p in papers if p["id"] in known or p["id"] in missing]
    requests, matches, outcome = 0, {}, {}
    for n, paper in enumerate(targets, 1):
        feed, sent = fetch(paper["title"])
        requests += sent
        results = list(entries(feed))
        found = match(paper, results)
        if found:
            matches[paper["id"]] = found
        same_title = any(title_key(r["title"]) == title_key(paper["title"]) for r in results)
        outcome[paper["id"]] = ("matched" if found else "no_result" if not results
                                else "same_title_other_authors" if same_title else "other_titles")
        if sent and requests % 50 == 0:
            print(f"{n}/{len(targets)} searched, {len(matches)} matched", flush=True)

    found_known = [pid for pid in known if pid in matches]
    correct = sum(matches[pid]["arxiv_id"] == known[pid] for pid in found_known)
    filled = [pid for pid in missing if pid in matches and matches[pid]["abstract"]]
    rows = [{"id": pid, **matches[pid]} for pid in sorted(matches)]
    (ROOT / "data/arxiv.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    summary = {
        "crawled_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "api": API,
        "searched": len(targets),
        "unique_titles": len({title_key(p["title"]) for p in targets}),
        "matched": len(matches),
        "check_set": {"papers": len(known), "matched": len(found_known), "correct": correct,
                      "precision": correct / len(found_known) if found_known else 0.0,
                      "recall": correct / len(known) if known else 0.0},
        "without_abstract": {"papers": len(missing), "abstracts_filled": len(filled),
                             **{k: sum(outcome[pid] == k for pid in missing)
                                for k in ("matched", "no_result", "other_titles", "same_title_other_authors")}},
        "primary_categories": dict(Counter(r["primary_category"] for r in rows).most_common(10)),
        "responses_cached": len(list(CACHE.glob("*.xml"))),
        "file_sha256": hashlib.sha256((ROOT / "data/arxiv.jsonl").read_bytes()).hexdigest(),
    }
    (ROOT / "artifacts/arxiv_crawl.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
