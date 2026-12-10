"""What citing papers say about the papers they cite: the citation sentences of our graph, from Semantic Scholar, and
the citation sentences that Athar (2011) labeled by hand.

For each corpus paper that cites another corpus paper, the Semantic Scholar Graph API lists its references with the
sentences that cite them. We keep the sentences of the links that our graph also has, matching the cited paper by its
MAG id, DOI or arXiv id, and drop contexts of fewer than six words, which are fragments such as lists of reference
numbers. Athar's corpus holds 8,736 citation sentences from the ACL Anthology, labeled positive, negative or
objective, and a list of 82 polar phrases. Their page is gone, so we take the copies that the Internet Archive kept.
Both stay in data/raw, which git ignores, since they come without a license to share them again.

    uv run python -m scripts.collect_citations
"""
import io
import json
import time
import zipfile
from collections import Counter
from pathlib import Path

import httpx

from scripts.collect import RAW

ROOT = Path(__file__).resolve().parents[1]
S2 = "https://api.semanticscholar.org/graph/v1/paper/{}/references"
ATHAR = "http://web.archive.org/web/2019/http://cl.awaisathar.com/citation-sentiment-corpus/"
AGENT = {"User-Agent": "ResearchLens/1.0 (academic metadata research)"}
ARXIV_DOI = "10.48550/arxiv."
MIN_WORDS = 6


def doi(paper):
    return (paper.get("doi") or "").removeprefix("https://doi.org/").lower()


def lookups(paper):
    """The ids Semantic Scholar may know a paper by: the MAG id, which OpenAlex ids below W4200000000 keep, then the
    arXiv id or the DOI."""
    number, found = paper["id"][1:], []
    if paper["id"].startswith("W") and number.isdigit() and int(number) < 4_200_000_000:
        found.append(f"MAG:{number}")
    if doi(paper).startswith(ARXIV_DOI):
        found.append("ARXIV:" + doi(paper)[len(ARXIV_DOI):])
    elif doi(paper):
        found.append(f"DOI:{doi(paper)}")
    return found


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
    """The references of a paper with their citation sentences, or None when Semantic Scholar does not know the id.
    Waits after a rate limit."""
    for attempt in range(8):
        try:
            response = httpx.get(S2.format(paper_id), params={"fields": "contexts,externalIds", "limit": 1000},
                                 headers=AGENT, timeout=60)
        except httpx.TransportError:
            time.sleep(2 ** attempt)
            continue
        if response.status_code == 404:
            return None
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


def status(answer):
    """What Semantic Scholar gave for one citing paper."""
    if answer.get("data"):
        return "references"
    if "elided by the publisher" in json.dumps(answer.get("citingPaperInfo") or {}):
        return "withheld by the publisher"
    return "unknown or without references"


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    athar()
    papers = [json.loads(line) for line in (ROOT / "data/papers.jsonl").open()]
    ids, keys = {p["id"] for p in papers}, corpus_keys(papers)
    rows, answers, withheld, fragments = [], Counter(), Counter(), 0
    for paper in papers:
        links = ids.intersection(paper.get("references") or [])
        if not links:
            continue
        if not lookups(paper):
            answers["no identifier to look up"] += 1
            continue
        path = RAW / f"s2-references-{paper['id']}.json"
        if not path.exists():
            for paper_id in lookups(paper):
                answer = references(paper_id)
                time.sleep(1.1)  # the shared limit of the API without a key
                if answer is not None:
                    break
            path.write_text(json.dumps(answer or {"data": []}))
        answer = json.loads(path.read_text())
        answers[status(answer)] += 1
        if status(answer) == "withheld by the publisher":
            withheld[doi(paper).split("/")[0]] += 1  # the DOI prefix names the publisher
        found = {}
        for edge in answer.get("data") or []:
            cited = cited_id((edge.get("citedPaper") or {}).get("externalIds") or {}, keys)
            if cited in links:
                found.setdefault(cited, []).extend(edge.get("contexts") or [])
        for cited, contexts in sorted(found.items()):
            contexts = list(dict.fromkeys(" ".join(c.split()) for c in contexts))
            sentences = [c for c in contexts if len(c.split()) >= MIN_WORDS]
            fragments += len(contexts) - len(sentences)
            if sentences:
                rows.append({"citing": paper["id"], "cited": cited, "contexts": sentences})
    with (ROOT / "data/citation_contexts.jsonl").open("w") as out:
        out.writelines(json.dumps(row) + "\n" for row in rows)
    summary = {"citing_papers": sum(answers.values()), "answers": dict(answers.most_common()),
               "withheld_by_doi_prefix": dict(withheld.most_common(8)),
               "fragments_dropped": fragments, "links_with_sentences": len(rows),
               "sentences": sum(len(r["contexts"]) for r in rows)}
    (ROOT / "artifacts/citation_collection.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
