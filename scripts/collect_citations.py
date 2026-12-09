"""What citing papers say about the papers they cite: the citation sentences of our graph, from Semantic Scholar, and
the citation sentences that Athar (2011) labelled by hand.

For each corpus paper that cites another corpus paper, the Semantic Scholar Graph API lists its references with the
sentences that cite them. We keep the sentences of the links that our graph also has, matching the cited paper by its
MAG id, DOI or arXiv id. Athar's corpus holds 8,736 citation sentences from the ACL Anthology, labelled positive,
negative or objective, and a list of 82 polar phrases. Their page is gone, so we take the copies that the Internet
Archive kept. Both stay in data/raw, which git ignores, since they come without a license to share them again.

    uv run python -m scripts.collect_citations
"""
import io
import json
import time
import zipfile
from pathlib import Path

import httpx

from scripts.collect import RAW

ROOT = Path(__file__).resolve().parents[1]
S2 = "https://api.semanticscholar.org/graph/v1/paper/{}/references"
ATHAR = "http://web.archive.org/web/2019/http://cl.awaisathar.com/citation-sentiment-corpus/"
AGENT = {"User-Agent": "ResearchLens/1.0 (academic metadata research)"}
ARXIV_DOI = "10.48550/arxiv."


def doi(paper):
    return (paper.get("doi") or "").removeprefix("https://doi.org/").lower()


def lookup(paper):
    """The id Semantic Scholar knows a paper by: the MAG id, which OpenAlex ids below W4200000000 keep, else the DOI."""
    number = paper["id"][1:]
    if paper["id"].startswith("W") and number.isdigit() and int(number) < 4_200_000_000:
        return f"MAG:{number}"
    if doi(paper).startswith(ARXIV_DOI):
        return "ARXIV:" + doi(paper)[len(ARXIV_DOI):]
    return f"DOI:{doi(paper)}" if doi(paper) else None


def corpus_keys(papers):
    """Corpus id by MAG id, DOI and arXiv id, the external ids that Semantic Scholar gives a cited paper."""
    keys = {}
    for p in papers:
        if p["id"].startswith("W") and p["id"][1:].isdigit():
            keys["MAG", p["id"][1:]] = p["id"]
        if doi(p):
            keys["DOI", doi(p)] = p["id"]
            if doi(p).startswith(ARXIV_DOI):
                keys["ARXIV", doi(p)[len(ARXIV_DOI):]] = p["id"]
    return keys


def cited_id(external, keys):
    """The corpus id of a cited paper, from the external ids that Semantic Scholar gives it, or None."""
    for kind, name in (("MAG", "MAG"), ("DOI", "DOI"), ("ARXIV", "ArXiv")):
        key = kind, str(external.get(name) or "").lower()
        if key in keys:
            return keys[key]
    return None


def references(paper_id):
    """The references of a paper with their citation sentences. Waits after a rate limit; a paper that Semantic
    Scholar does not know has none."""
    for attempt in range(8):
        try:
            response = httpx.get(S2.format(paper_id), params={"fields": "contexts,externalIds", "limit": 1000},
                                 headers=AGENT, timeout=60)
        except httpx.TransportError:
            time.sleep(2 ** attempt)
            continue
        if response.status_code == 404:
            return {"data": []}
        if response.status_code == 429 or response.status_code >= 500:
            time.sleep(min(60, 2 ** attempt * 2))
            continue
        response.raise_for_status()
        return response.json()
    raise RuntimeError(f"Exhausted retries: {paper_id}")


def athar():
    """Athar's corpus and polar phrases, from the Internet Archive."""
    corpus, phrases = RAW / "citation_sentiment_corpus.txt", RAW / "polar_phrases.txt"
    if not corpus.exists():
        archive = httpx.get(ATHAR + "citation_sentiment_corpus.zip", headers=AGENT, timeout=120, follow_redirects=True)
        with zipfile.ZipFile(io.BytesIO(archive.raise_for_status().content)) as z:
            corpus.write_bytes(z.read("citation_sentiment_corpus.txt"))
    if not phrases.exists():
        page = httpx.get(ATHAR + "polar_phrases.txt", headers=AGENT, timeout=120, follow_redirects=True)
        phrases.write_bytes(page.raise_for_status().content)


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    athar()
    papers = [json.loads(line) for line in (ROOT / "data/papers.jsonl").open()]
    ids, keys = {p["id"] for p in papers}, corpus_keys(papers)
    rows = []
    for paper in papers:
        links = ids.intersection(paper.get("references") or [])
        if not links or lookup(paper) is None:
            continue
        path = RAW / f"s2-references-{paper['id']}.json"
        if not path.exists():
            path.write_text(json.dumps(references(lookup(paper))))
            time.sleep(1.1)  # the shared limit of the API without a key
        found = {}
        for edge in json.loads(path.read_text()).get("data") or []:
            cited = cited_id((edge.get("citedPaper") or {}).get("externalIds") or {}, keys)
            if cited in links:
                found.setdefault(cited, []).extend(edge.get("contexts") or [])
        for cited, contexts in sorted(found.items()):
            sentences = list(dict.fromkeys(" ".join(c.split()) for c in contexts))
            if sentences:
                rows.append({"citing": paper["id"], "cited": cited, "contexts": sentences})
    with (ROOT / "data/citation_contexts.jsonl").open("w") as out:
        out.writelines(json.dumps(row) + "\n" for row in rows)
    links = sum(len(ids.intersection(p.get("references") or [])) for p in papers)
    print(f"{len(rows)} of {links} citation links have a citation sentence")


if __name__ == "__main__":
    main()
