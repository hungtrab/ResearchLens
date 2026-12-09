"""The API harvester: eight topic queries to OpenAlex, and the ICLR 2017 papers and reviews of PeerRead on GitHub.
Each PeerRead paper is looked up on OpenAlex by its title, so that it joins the citation graph, and the records of
one paper are merged. Every response is cached in data/raw, so a second run sends no request and writes the same
files.

    uv run python scripts/collect.py
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
import re
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

import httpx

from researchlens.catalog import title_key
from researchlens.reviews import deduplicate
from researchlens.sources import abstract

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
TOPICS = ["graph neural networks", "information retrieval", "recommender systems", "sentiment analysis",
          "large language models", "deep learning", "reinforcement learning", "knowledge graphs"]
FIELDS = ("id,doi,title,publication_year,authorships,primary_location,abstract_inverted_index,referenced_works,"
          "cited_by_count,topics,open_access")
PAGE = 200  # the largest page OpenAlex serves
PEERREAD = "https://github.com/allenai/PeerRead/blob"
# Scores from 1 to 5 that some PeerRead reviews give three aspects which our aspect rules also look for.
ASPECT_SCORES = ("ORIGINALITY", "SOUNDNESS_CORRECTNESS", "CLARITY")
AUTOCOMPLETE = "https://api.openalex.org/autocomplete/works"  # title lookups that cost no API credit


def get(url, params=None):
    """A JSON response. Waits and retries after a rate limit, a server error or a broken connection."""
    for attempt in range(5):
        try:
            response = httpx.get(url, params=params, timeout=60, follow_redirects=True,
                                 headers={"User-Agent": "ResearchLens/1.0 (academic metadata research)"})
            if response.status_code in (429, 500, 502, 503, 504):
                time.sleep(min(2 ** attempt, 15))
                continue
            response.raise_for_status()
            return response.json()
        except httpx.TransportError:
            if attempt == 4:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError(f"Exhausted retries: {url}")


def cached(path, url, params=None):
    """The JSON saved in path, fetched first when the file does not exist yet."""
    if not path.exists():
        path.write_text(json.dumps(get(url, params)), encoding="utf8")
        time.sleep(0.3)  # stay well below the rate limits
    return json.loads(path.read_text())


def openalex_paper(w, topic):
    location = w.get("primary_location") or {}
    source = location.get("source") or {}
    return {"id": w["id"].rsplit("/", 1)[-1], "title": w["title"], "abstract": abstract(w.get("abstract_inverted_index")),
            "year": w.get("publication_year"), "authors": [a["author"]["display_name"] for a in w.get("authorships", [])],
            "venue": source.get("display_name") or "Unknown venue", "doi": w.get("doi"), "url": w.get("doi") or w["id"],
            "pdf_url": location.get("pdf_url"), "open_access": (w.get("open_access") or {}).get("is_oa", False),
            "topics": [t["display_name"] for t in w.get("topics", [])], "collection_topic": topic,
            "citations": w.get("cited_by_count", 0),
            "references": [x.rsplit("/", 1)[-1] for x in w.get("referenced_works", [])], "source": "OpenAlex"}


LETTERS = str.maketrans("łŁøØđĐ", "lLoOdD")  # letters that Unicode does not split into a base letter and an accent


def person(author):
    """First initial and surname in plain lower case: "Thomas N. Kipf" and "Kipf, T." both give "t kipf"."""
    plain = unicodedata.normalize("NFKD", author.translate(LETTERS)).encode("ascii", "ignore").decode().lower()
    if "," in plain:
        surname, given = plain.split(",", 1)
        plain = given + " " + surname
    words = re.findall(r"[a-z]+", plain)
    return f"{words[0][0]} {words[-1]}" if words else ""


def same_paper(a, b):
    """Two records of one paper: the same title after dropping case and punctuation, and the same first author,
    compared by first initial and surname."""
    return (title_key(a["title"]) == title_key(b["title"]) and bool(a["authors"]) and bool(b["authors"])
            and person(a["authors"][0]) == person(b["authors"][0]) != "")


def merge_duplicates(papers):
    """One record per paper. The most cited record of a group keeps its id and metadata, with the earliest year, an
    abstract and the citation links of all records. Returns the records and a map from every id to the id kept."""
    groups, by_title = [], {}
    for p in papers:
        same_title = by_title.setdefault(title_key(p["title"]), [])
        group = next((g for g in same_title if any(same_paper(p, q) for q in g)), None)
        if group is None:
            group = []
            same_title.append(group)
            groups.append(group)
        group.append(p)
    kept, records = {}, []
    for group in groups:
        keep = max(group, key=lambda p: p["citations"] or 0)  # the first one when citations tie
        years = [p["year"] for p in group if p["year"]]
        record = dict(keep, year=min(years, default=None),
                      abstract=next((p["abstract"] for p in [keep, *group] if p["abstract"]), ""),
                      references=[r for p in group for r in p["references"]])
        if len(group) > 1:
            record["alternate_ids"] = [p["id"] for p in group if p is not keep]
        kept.update((p["id"], keep["id"]) for p in group)
        records.append(record)
    for p in records:
        p["references"] = list(dict.fromkeys(kept.get(r, r) for r in p["references"] if kept.get(r, r) != p["id"]))
    return records, kept


def drop_authorless(papers):
    """Records without authors are proceedings volumes, book reviews or entries with missing metadata, not papers
    to read. They leave, with the citation links to them."""
    dropped = {p["id"] for p in papers if not p["authors"]}
    return [dict(p, references=[r for r in p["references"] if r not in dropped]) for p in papers if p["authors"]]


def harvest(per_topic):
    """The first per_topic works of each query, in the order of OpenAlex. A work found twice keeps its first topic."""
    papers = {}
    for topic in TOPICS:
        for page in range(1, (per_topic + PAGE - 1) // PAGE + 1):
            params = {"search": topic, "filter": "language:en,to_publication_date:2025-12-31", "per-page": PAGE,
                      "page": page, "select": FIELDS}
            if os.getenv("OPENALEX_API_KEY"):
                params["api_key"] = os.environ["OPENALEX_API_KEY"]
            path = RAW / f"openalex-{topic.replace(' ', '-')}-{page}.json"
            for w in cached(path, "https://api.openalex.org/works", params)["results"][:per_topic - (page - 1) * PAGE]:
                pid = w["id"].rsplit("/", 1)[-1]
                if w.get("title") and pid not in papers:
                    papers[pid] = openalex_paper(w, topic)
            print(topic, page, len(papers), flush=True)
    return papers


def openalex_matches(paper):
    """The ids of the OpenAlex works that are the same paper as a PeerRead paper, from a title lookup."""
    path = RAW / f"openalex-autocomplete-{hashlib.sha256(title_key(paper['title']).encode()).hexdigest()[:16]}.json"
    found = cached(path, AUTOCOMPLETE, {"q": paper["title"]})["results"]
    return [w["id"].rsplit("/", 1)[-1] for w in found
            if same_paper(paper, {"title": w["display_name"], "authors": (w.get("hint") or "").split(", ")})]


def openalex_works(ids):
    """The full OpenAlex records of these works, 50 per request."""
    ids, works = sorted(ids), []
    for start in range(0, len(ids), 50):
        chunk = ids[start:start + 50]
        path = RAW / f"openalex-works-{hashlib.sha256('|'.join(chunk).encode()).hexdigest()[:16]}.json"
        params = {"filter": "openalex:" + "|".join(chunk), "per-page": 50, "select": FIELDS}
        works += cached(path, "https://api.openalex.org/works", params)["results"]
    return works


def peerread(papers):
    """Adds the ICLR 2017 papers of PeerRead to papers, each with the OpenAlex works that hold the same paper, and
    returns their scored reviews and the PeerRead commit."""
    tree = cached(RAW / "peerread-tree.json", "https://api.github.com/repos/allenai/PeerRead/git/trees/master",
                  {"recursive": 1})
    sha = tree["sha"]
    files = [x["path"] for x in tree["tree"]
             if x["path"].startswith("data/iclr_2017/") and "/reviews/" in x["path"] and x["path"].endswith(".json")]

    def fetch(path):
        url = f"https://raw.githubusercontent.com/allenai/PeerRead/{sha}/{path}"
        return path, cached(RAW / f"peerread-{path.split('/')[2]}-{Path(path).name}", url)

    reviews, added = [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
        for path, p in pool.map(fetch, files):
            url = f"{PEERREAD}/{sha}/{path}"
            pid = "PR" + Path(path).stem
            if pid not in papers:
                authors = p.get("authors", [])
                if isinstance(authors, str):
                    authors = [a.strip() for a in authors.split(",") if a.strip()]
                papers[pid] = {"id": pid, "title": p["title"], "abstract": p.get("abstract", ""), "year": 2017,
                               "authors": authors, "venue": "ICLR 2017 submissions", "doi": None, "url": url,
                               "pdf_url": None, "open_access": False, "topics": ["Machine Learning"],
                               "collection_topic": "peer review", "citations": 0, "references": [],
                               "source": "PeerRead"}
                added.append(papers[pid])
            for i, r in enumerate(p.get("reviews", [])):
                # Only scored reviews: no author replies, meta reviews or public comments.
                score, body = r.get("RECOMMENDATION"), r.get("comments", "").strip()
                if score is None or not body or r.get("IS_META_REVIEW"):
                    continue
                try:
                    score = float(score)
                except (TypeError, ValueError):
                    continue
                reviews.append({"id": f"{pid}-r{i}", "paper_id": pid, "text": body, "rating": score,
                                "aspect_scores": {k.lower(): int(r[k]) for k in ASPECT_SCORES if k in r},
                                "split": path.split("/")[2], "source": "PeerRead ICLR 2017", "source_url": url})
    found = {wid for p in added for wid in openalex_matches(p)} - set(papers)
    for w in openalex_works(found):
        papers.setdefault(w["id"].rsplit("/", 1)[-1], dict(openalex_paper(w, "peer review"), source="PeerRead"))
    reviews = deduplicate(reviews)
    print("Unique scored reviews:", len(reviews), "OpenAlex works found for PeerRead papers:", len(found), flush=True)
    return reviews, sha


def write_jsonl(name, rows):
    target = ROOT / f"data/{name}.jsonl"
    temp = target.with_suffix(".jsonl.tmp")
    temp.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf8")
    temp.replace(target)
    return hashlib.sha256(target.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--per-topic", type=int, default=400)
    parser.add_argument("--skip-reviews", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.per_topic <= 10000:
        parser.error("--per-topic must be between 1 and 10000")
    RAW.mkdir(parents=True, exist_ok=True)
    papers = harvest(args.per_topic)
    reviews, sha = ([], None) if args.skip_reviews else peerread(papers)
    records, kept = merge_duplicates(list(papers.values()))
    authored = drop_authorless(records)
    reviews = [dict(r, paper_id=kept[r["paper_id"]]) for r in reviews]
    files = {"papers": write_jsonl("papers", authored), "reviews": write_jsonl("reviews", reviews)}
    provenance = {"collected_at": datetime.now(timezone.utc).isoformat(), "papers": len(authored),
                  "dropped_without_authors": len(records) - len(authored),
                  "reviews": len(reviews), "topics": TOPICS,
                  "selection": f"First {args.per_topic} relevance-ranked OpenAlex works per query, English, "
                               "publication date <= 2025-12-31; union with PeerRead ICLR 2017 and the OpenAlex "
                               "works of its papers; records with the same title and first author merged; records "
                               "without authors dropped.",
                  "openalex": "https://api.openalex.org/works", "peerread_commit": sha, "files": files}
    (ROOT / "data/provenance.json").write_text(json.dumps(provenance, indent=2))
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
