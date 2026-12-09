"""Papers of 2026 for one more run of Test 1, fetched from OpenAlex after every method and setting was frozen.

The corpus stops at the end of 2025, so no paper of 2026 was seen while we built, chose or tuned a method. We fixed
this protocol in the commit that added this script, before fetching any of these papers:

1. For each block of 100 corpus papers in the order of their ids, OpenAlex gives a random sample of 200 works
   published in 2026 that cite a paper of the block (seed 42). A work found in several blocks counts once, and works
   of the corpus are left out.
2. A reference to a corpus paper that OpenAlex has since merged into another record counts as a reference to the
   corpus paper.
3. scripts/evaluate_temporal.py --cutoff 2025 --later data/fresh_2026.jsonl runs Test 1 on these works, unchanged:
   every work with at least six references in the corpus hides a third of them, the rest is the library, and every
   method of the app ranks the corpus for it. We run it once and report what it gives, and change no method or
   setting afterwards.

    uv run python -m scripts.collect_fresh
"""
import json
from pathlib import Path

from scripts.collect import RAW, cached

ROOT = Path(__file__).resolve().parents[1]
BLOCK, SAMPLE = 100, 200


def short(url):
    return url.rsplit("/", 1)[-1]


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    corpus = sorted(p["id"] for p in map(json.loads, (ROOT / "data/papers.jsonl").open()) if p["id"].startswith("W"))
    works, merged = {}, {}
    for start in range(0, len(corpus), BLOCK):
        block = corpus[start:start + BLOCK]
        params = {"filter": f"cites:{'|'.join(block)},publication_year:2026", "sample": SAMPLE, "seed": 42,
                  "per-page": SAMPLE, "select": "id,title,publication_year,type,referenced_works"}
        page = cached(RAW / f"fresh-2026-{start}.json", "https://api.openalex.org/works", params)
        merged.update({short(m["merge_into_id"]): short(m["id"]) for m in page["meta"].get("merged_ids") or []})
        works.update((short(w["id"]), w) for w in page["results"])
    ids, kept = set(corpus), 0
    with (ROOT / "data/fresh_2026.jsonl").open("w") as out:
        for wid, w in sorted(works.items()):
            if wid in ids:
                continue
            references = sorted({merged.get(short(r), short(r)) for r in w.get("referenced_works") or []})
            out.write(json.dumps({"id": wid, "title": w.get("title"), "year": w["publication_year"],
                                  "type": w.get("type"), "references": references}) + "\n")
            kept += 1
    print(f"{len(works)} works sampled, {kept} outside the corpus, {len(merged)} merged corpus records")


if __name__ == "__main__":
    main()
