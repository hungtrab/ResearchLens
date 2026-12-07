"""Answers for a reader who is new to a topic and has saved nothing yet.

1. The question is searched like a query in the search box, by words (BM25) and by meaning (embeddings) merged.
2. The five best hits stand in for saved papers, and co-citation ranks the papers cited together with them.
3. Reciprocal rank fusion merges the two lists. Test 4 chose these settings on its validation year.
A language model, when one is configured, then answers from the retrieved papers only, and the code checks every
phrase it quotes as evidence.
"""
import json
import os
import re
import time

import httpx
import numpy as np

from researchlens.mining import DEPTH, RRF_K, rank_positions, reciprocal_rank_fusion

REASONING = "low"  # the model's default reasoning step ran out of tokens on 14 of 74 calls
SEEDS = 5  # how many of the best hits stand in for saved papers


def search_hits(engine, question, method="bm25_embedding"):
    return [x["id"] for x in engine.search(question, method, limit=DEPTH, syntax=False)["items"]]


def expand(engine, hits, seeds=SEEDS, expander="cocitation"):
    """The hits merged by reciprocal rank fusion with the list of the recommender named by expander, started from the
    first seeds hits. The recommender leaves out the papers it starts from, as a reader has saved them; here they are
    candidates too and head its list."""
    if not seeds or not hits:
        return hits
    found = hits[:seeds] + [x["id"] for x in engine.recommend(hits[:seeds], DEPTH, expander, 0)["items"]]
    lists = [rank_positions(engine.pos[pid] for pid in ids) for ids in (hits, found)]
    fused = reciprocal_rank_fusion(lists, len(engine.ids))
    return [engine.ids[i] for i in np.argsort(-fused, kind="stable") if fused[i] > 0]


def retrieve(engine, question, method="bm25_embedding", seeds=SEEDS, expander="cocitation"):
    """Paper ids for the question, best first."""
    return expand(engine, search_hits(engine, question, method), seeds, expander)


def starting_points(engine, question, limit=10):
    """The papers for a question as the app shows them to a reader with an empty library, each with its evidence."""
    method = "bm25_embedding" if engine.vectors is not None else "bm25"
    hits = search_hits(engine, question, method)
    rank = {pid: r for r, pid in enumerate(hits, 1)}
    witnesses = engine.co_citation_witnesses(hits[:SEEDS])
    items = []
    for pid in expand(engine, hits)[:limit]:
        evidence = witnesses.get(pid, [])
        parts = [f"Search rank {rank[pid]} for your question"] if pid in rank else []
        if evidence:
            parts.append(f"{len(evidence)} paper{'s' * (len(evidence) != 1)} cite{'s' * (len(evidence) == 1)} it "
                         "together with one of the five best search results")
        reason = "; ".join(parts) + f". Merged by reciprocal rank fusion, k={RRF_K}."
        items.append(dict(engine.summary(engine.pos[pid]), reason=reason, witnesses=engine.titled_witnesses(evidence)))
    return items


SYSTEM = "You help a student who is new to a research topic decide what to read."
ANSWER_RULES = """Rules:
- Use only these papers and mention no other paper.
- Write at most five sentences. Each sentence relies on one or more of the papers.
- For every paper a sentence relies on, copy a phrase of 5 to 15 words from that paper's title or abstract, word for
  word, as evidence.
- Then list up to five paper numbers to read first, the most useful first.
Answer with JSON only, in this form:
{"sentences": [{"text": "...", "quotes": {"2": "phrase copied from paper 2"}}], "read_first": [2, 5, 1]}"""


def answer_prompt(question, papers):
    """The question and the retrieved papers, numbered from 1, each with at most 120 words of its abstract."""
    lines = [f"Topic: {question}", "I have not read anything on this topic yet. Using only the papers below, tell me "
             "which ones to read first and what each contributes.", "", "Papers:"]
    for n, p in enumerate(papers, 1):
        abstract = " ".join((p.get("abstract") or "").split()[:120])
        lines.append(f"[{n}] {p['title']} ({p.get('year') or 'n.d.'}). {abstract}".rstrip())
    return "\n".join(lines + ["", ANSWER_RULES])


def closed_book_prompt(question, last_year):
    return (f"Topic: {question}\nI have not read anything on this topic yet. Recommend up to five existing research "
            f"papers published in {last_year} or earlier to read first, the most useful first.\nAnswer with JSON only, "
            'in this form: {"papers": [{"title": "...", "first_author": "...", "year": 2017}]}')


def parse(text):
    """The JSON object in a model answer, or None when there is none."""
    start, end = text.find("{"), text.rfind("}")
    try:
        return json.loads(text[start:end + 1]) if 0 <= start < end else None
    except json.JSONDecodeError:
        return None


def words(text):
    return " " + " ".join(re.findall(r"[a-z0-9]+", text.lower())) + " "  # spaces at both ends match whole words


def field(reply, key, kind=list):
    """One field of the model's JSON answer, or an empty one when the model sent something of another kind."""
    value = (reply or {}).get(key) if isinstance(reply, dict) else None
    return value if isinstance(value, kind) else kind()


def check(answer, papers):
    """Each sentence with its quotes, and whether each quote really appears in the paper it cites."""
    checked = []
    for sentence in (s for s in field(answer, "sentences") if isinstance(s, dict)):
        quotes = []
        for number, quote in field(sentence, "quotes", dict).items():
            n = int(number) if str(number).isdigit() else 0
            source = papers[n - 1] if 1 <= n <= len(papers) else None
            quote = str(quote)
            found = bool(source) and len(words(quote).split()) >= 3 and \
                words(quote) in words(source["title"] + ". " + (source.get("abstract") or ""))
            quotes.append(dict(paper=n, quote=quote, valid_number=bool(source), found=found))
        checked.append(dict(text=str(sentence.get("text", "")), quotes=quotes))
    return checked


def answer(engine, question):
    """A short answer from the ten papers retrieved for the question, with every quote checked against its paper."""
    papers = [engine.by_id[pid] for pid in retrieve(engine, question)[:10]]
    reply = parse(complete(answer_prompt(question, papers)))
    numbers = [n for n in field(reply, "read_first") if isinstance(n, int) and 1 <= n <= len(papers)]
    return dict(sentences=check(reply, papers), read_first=[papers[n - 1]["id"] for n in dict.fromkeys(numbers)],
                papers=[engine.summary(engine.pos[p["id"]]) for p in papers])


def configured():
    return all(os.environ.get(k) for k in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"))


def complete(prompt, max_tokens=8192):
    """One answer from the OpenAI-compatible endpoint in LLM_BASE_URL, LLM_API_KEY and LLM_MODEL. Streamed, so the
    gateway does not time out while a reasoning model thinks; retried while the shared endpoint is busy."""
    base, key, model = (os.environ[k] for k in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"))
    body = dict(model=model, temperature=0, max_tokens=max_tokens, stream=True, reasoning_effort=REASONING,
                messages=[{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}])
    with httpx.Client(base_url=base.rstrip("/"), headers={"Authorization": f"Bearer {key}"}, timeout=600) as client:
        for attempt in range(6):
            try:
                with client.stream("POST", "/chat/completions", json=body) as response:
                    if response.status_code in (429, 500, 502, 503, 504):
                        time.sleep(min(10 * 2 ** attempt, 120))
                        continue
                    response.raise_for_status()
                    parts = []
                    for line in response.iter_lines():
                        if line.startswith("data: ") and line != "data: [DONE]":
                            parts += [c.get("delta", {}).get("content") or "" for c in json.loads(line[6:])["choices"]]
                    if "".join(parts).strip() or attempt:  # an empty answer ran out of tokens: one more try
                        return "".join(parts)
            except httpx.TransportError:
                time.sleep(min(10 * 2 ** attempt, 120))
    raise RuntimeError("The language model endpoint is unavailable")
