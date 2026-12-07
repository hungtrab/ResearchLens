"""RAG answers to Test 4 questions, against the same language model without retrieval.

For 50 questions drawn from Test 4 with seed 42, the model reads the ten papers that the retrieval of Test 4 returns:
the merged search, then co-citation from its five best hits. It must back every sentence with a phrase copied from
each paper it relies on, and the code looks for each phrase in that paper. The same model is also asked with no papers. Both answers end with five papers to
read first, and a paper counts as a hit when the paper of the question cites it in its full OpenAlex reference list.
A paper named without retrieval exists when its normalized title is a title of the corpus, or else when Semantic
Scholar finds the same title. A name in parentheses at the end, as in "... Multi-relational Data (TransE)", is dropped
first, since the model often adds one to a real title. A work that came from Microsoft Academic Graph keeps that id in OpenAlex after a W,
which links the two for the hit check. (OpenAlex now answers only 100 searches a day without an API key.)
Needs LLM_BASE_URL, LLM_API_KEY and LLM_MODEL for an OpenAI-compatible endpoint. Answers are cached.
    uv run python -m scripts.evaluate_rag_answers
"""
import argparse
import concurrent.futures
import hashlib
import json
import os
import random
import re
import threading
import time
from pathlib import Path

import httpx
import numpy as np

from researchlens.catalog import title_key
from researchlens.embedding import document_vectors
from researchlens.evaluation import bootstrap_mean
from researchlens.rag import REASONING, answer_prompt, check, closed_book_prompt, complete, field, parse, retrieve
from scripts.evaluate_rag import TEST, engine_at

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "artifacts/rag_answers_cache.jsonl"
LOOKUPS = ROOT / "data/raw/semantic_scholar_titles"
MATCH = "https://api.semanticscholar.org/graph/v1/paper/search/match"
AGENT = "ResearchLens/2.0 (course project)"
SAMPLE, CONTEXT, READ = 50, 10, 5


def title_of(record):
    """The title the model gave, without a name in parentheses at the end."""
    title = str(record.get("title", ""))
    return re.sub(r"\s*\([^()]*\)\s*$", "", title) or title


def lookup(title):
    """The Semantic Scholar record with the same normalized title, or None. Answers are cached on disk."""
    if not title_key(title):
        return None
    LOOKUPS.mkdir(parents=True, exist_ok=True)
    path = LOOKUPS / (hashlib.sha256(title_key(title).encode()).hexdigest()[:20] + ".json")
    if not path.exists():
        for attempt in range(12):  # the shared pool for programs without a key is often busy
            response = httpx.get(MATCH, params={"query": title, "fields": "title,year,externalIds"},
                                 headers={"User-Agent": AGENT}, timeout=60)
            if response.status_code != 429:
                break
            time.sleep(min(20 * 1.5 ** attempt, 180))
        if response.status_code != 404:  # 404 means no paper has a close title
            response.raise_for_status()
        path.write_text(response.text if response.status_code == 200 else '{"data": []}')
        time.sleep(3)
    return next((r for r in json.loads(path.read_text()).get("data", [])
                 if title_key(r.get("title") or "") == title_key(title)), None)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=SAMPLE)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    papers = [json.loads(line) for line in (ROOT / "data/papers.jsonl").open() if line.strip()]
    cites = {p["id"]: set(p.get("references", [])) for p in papers}
    by_title = {title_key(p["title"]): p["id"] for p in papers}
    engine = engine_at(papers, document_vectors(papers, ROOT / "artifacts/bge.npz")[0], TEST)
    tasks = json.loads((ROOT / "artifacts/rag_retrieval.json").read_text())["observations"]
    tasks = sorted(random.Random(42).sample(tasks, SAMPLE), key=lambda t: t["source"])[:args.limit]
    contexts = {t["source"]: [engine.by_id[pid] for pid in retrieve(engine, t["question"])[:CONTEXT]] for t in tasks}
    prompts = {t["source"]: (answer_prompt(t["question"], contexts[t["source"]]), closed_book_prompt(t["question"], TEST))
               for t in tasks}

    model, lock = os.environ["LLM_MODEL"], threading.Lock()
    cache = {r["prompt_sha256"]: r for r in map(json.loads, CACHE.read_text().splitlines())} if CACHE.exists() else {}

    def ask(prompt):
        key = hashlib.sha256(prompt.encode()).hexdigest()
        if key not in cache:
            started = time.perf_counter()
            row = dict(prompt_sha256=key, model=model, reasoning_effort=REASONING, answer=complete(prompt),
                       seconds=time.perf_counter() - started)
            with lock:
                cache[key] = row
                with CACHE.open("a") as out:
                    out.write(json.dumps(row) + "\n")
        return cache[key]

    every = [p for pair in prompts.values() for p in pair]
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        answers = dict(zip(every, pool.map(ask, every)))

    rows = []
    for task in tasks:
        context, (rag_prompt, closed_prompt) = contexts[task["source"]], prompts[task["source"]]
        rag, closed = answers[rag_prompt], answers[closed_prompt]
        answer = parse(rag["answer"])
        numbers = [n for n in field(answer, "read_first") if isinstance(n, int) and 1 <= n <= CONTEXT]
        read_first = [context[n - 1]["id"] for n in dict.fromkeys(numbers)][:READ]
        named = [title_of(r) for r in field(parse(closed["answer"]), "papers") if isinstance(r, dict)][:READ]
        # A title of the corpus names a known OpenAlex work; any other title is looked up.
        found = [None if title_key(t) in by_title else lookup(t) for t in named]
        cited = cites[task["source"]]
        mag = [f"W{(r.get('externalIds') or {}).get('MAG')}" if r else None for r in found]
        hits_closed = sum(m in cited or by_title.get(title_key(t)) in cited for m, t in zip(mag, named))
        exists = [title_key(t) in by_title or r is not None for t, r in zip(named, found)]
        sentences = check(answer, context)
        quotes = [q for s in sentences for q in s["quotes"]]
        rows.append(dict(
            source=task["source"], question=task["question"], parsed=answer is not None, sentences=len(sentences),
            sentences_without_quote=sum(not s["quotes"] for s in sentences), quotes=len(quotes),
            quotes_found=sum(q["found"] for q in quotes), outside_list=sum(not q["valid_number"] for q in quotes),
            missing_without_abstract=sum(not q["found"] and q["valid_number"] and not context[q["paper"] - 1].get("abstract")
                                         for q in quotes),
            hits_retrieval=len(cited.intersection(p["id"] for p in context[:READ])),
            hits_rag=len(cited.intersection(read_first)), read_first=len(read_first),
            hits_closed=hits_closed, named=len(named), named_found=sum(exists),
            named_in_corpus=sum(title_key(t) in by_title for t in named),
            seconds_rag=rag["seconds"], seconds_closed=closed["seconds"], read_first_ids=read_first,
            named_titles=named))

    def paired(a, b):
        delta = [(r[a] - r[b]) / READ for r in rows]
        return dict(mean=float(np.mean(delta)), ci95=bootstrap_mean(delta))

    total = lambda key: int(sum(r[key] for r in rows))  # noqa: E731
    result = dict(
        model=model, reasoning_effort=REASONING, questions=len(rows), context=CONTEXT, read=READ,
        parsed=total("parsed"), sentences=total("sentences"), sentences_without_quote=total("sentences_without_quote"),
        quotes=total("quotes"), quotes_found=total("quotes_found"), outside_list=total("outside_list"),
        missing_without_abstract=total("missing_without_abstract"),
        precision_at_5={k: total(f"hits_{k}") / (READ * len(rows)) for k in ("retrieval", "rag", "closed")},
        paired=dict(rag_minus_retrieval=paired("hits_rag", "hits_retrieval"),
                    rag_minus_closed=paired("hits_rag", "hits_closed"),
                    retrieval_minus_closed=paired("hits_retrieval", "hits_closed")),
        named=total("named"), named_found=total("named_found"), named_in_corpus=total("named_in_corpus"),
        seconds_p50=dict(rag=float(np.median([r["seconds_rag"] for r in rows])),
                         closed=float(np.median([r["seconds_closed"] for r in rows]))),
        observations=rows)
    if args.limit == SAMPLE:
        (ROOT / "artifacts/rag_answers.json").write_text(json.dumps(result, indent=2))
        CACHE.write_text("".join(json.dumps(answers[p]) + "\n" for p in every))  # only the answers used here
    print(json.dumps({k: v for k, v in result.items() if k != "observations"}, indent=1))


if __name__ == "__main__":
    main()
