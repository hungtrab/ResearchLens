"""Crawl the reviews that the NeurIPS 2020 proceedings publish for each accepted paper.

The proceedings list the papers of 2020 on one page, and the reviews of each paper are on a page of their own. Each
review there has eight sections, from Summary and Contributions to Additional Feedback. The crawler fetches through
the conference crawler, which reads the robots.txt of the host first (proceedings.neurips.cc has none) and caches
each page gzipped in data/conferences/raw. It waits a second after each request. The reviews go to
data/neurips_reviews.jsonl, which stays out of the repository since the proceedings state no license for them, and
a summary of the crawl to artifacts/neurips_crawl.json.

    uv run python -m scripts.crawl_neurips_reviews
"""
import hashlib
import html
import json
import re
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import httpx

from researchlens.catalog import title_key
from scripts.crawl_conferences import RAW, fetch

ROOT = Path(__file__).resolve().parents[1]
SITE = "https://proceedings.neurips.cc"
INDEX = SITE + "/paper_files/paper/2020"
DELAY = 1


def review_url(paper_hash):
    return f"{SITE}/paper_files/paper/2020/file/{paper_hash}-Review.html"


def page(url):
    """The page at the URL, waiting DELAY seconds after each request that the cache did not answer."""
    cached = (RAW / (hashlib.sha256(url.encode()).hexdigest() + ".gz")).exists()
    text = fetch(url)
    if not cached:
        time.sleep(DELAY)
    return text


def plain(fragment):
    """The text of an HTML fragment, with a line break for each paragraph or break."""
    return html.unescape(re.sub(r"<[^>]+>", "", re.sub(r"(?i)<br\s*/?>|</p>", "\n", fragment))).strip()


def reviews_of(text):
    """The reviews of one page, each a dict from the name of a section to its text."""
    body = text.split("</body>")[0]
    reviews = []
    for part in re.split(r"<h3>\s*Review \d+\s*</h3>", body)[1:]:
        pieces = re.split(r"<u><b>(.*?)</b></u>", part)
        reviews.append({html.unescape(name).strip(): plain(section).lstrip(":").strip()
                        for name, section in zip(pieces[1::2], pieces[2::2])})
    return reviews


def listed(text):
    """Hash and title of each paper on the index page."""
    return [(key, html.unescape(title).strip()) for key, title in
            re.findall(r'href="/paper_files/paper/2020/hash/([0-9a-f]+)-Abstract\.html"[^>]*>([^<]+)</a>', text)]


def main():
    corpus = {title_key(p["title"]): p["id"] for p in map(json.loads, (ROOT / "data/papers.jsonl").open())
              if p.get("title")}
    papers = listed(page(INDEX))
    rows, missing = [], []
    for n, (key, title) in enumerate(papers, 1):
        try:
            reviews = reviews_of(page(review_url(key)))
        except httpx.HTTPStatusError:
            missing.append(key)
            continue
        rows.append(dict(hash=key, title=title, paper_id=corpus.get(title_key(title)), url=review_url(key),
                         reviews=reviews))
        if n % 100 == 0:
            print(f"{n}/{len(papers)} pages", flush=True)
    path = ROOT / "data/neurips_reviews.jsonl"
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    summary = dict(crawled_at=datetime.now(timezone.utc).isoformat(timespec="seconds"), index=INDEX,
                   papers_listed=len(papers), pages=len(rows), pages_missing=missing,
                   reviews=sum(len(row["reviews"]) for row in rows),
                   sections=dict(Counter(name for row in rows for review in row["reviews"] for name in review)),
                   papers_in_corpus=sorted(row["paper_id"] for row in rows if row["paper_id"]),
                   file_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (ROOT / "artifacts/neurips_crawl.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "papers_in_corpus"}, indent=2))


if __name__ == "__main__":
    main()
