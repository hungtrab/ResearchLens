"""Records of one paper are merged with the earliest year and the references of every version (scripts/collect.py).
A reference that only a later version holds then dates back to the earliest year, so a graph cut at year t can hold a
citation that did not exist at t. This check rebuilds the groups from the cached OpenAlex responses, counts such
citations and the steps from the query results to the corpus, and writes artifacts/merged_versions.json. Test 1
without these citations: scripts/evaluate_temporal.py --without-late-versions. Needs the cache of make collect."""
import collections
import contextlib
import io
import json
from pathlib import Path

from scripts import collect

ROOT = Path(__file__).resolve().parents[1]


def shared_titles(final):
    """Hidden papers of each test whose title equals the title of a saved paper of the same task."""
    counts = {}
    for name in ("temporal_recovery", "author_next", "random_split", "temporal_recovery_fresh_2026"):
        tasks = json.loads((ROOT / f"artifacts/{name}.json").read_text())["observations"]
        titles = lambda ids: {collect.title_key(final[i]["title"]) for i in ids if i in final}  # noqa: E731
        counts[name] = dict(targets=sum(len(t["targets"]) for t in tasks),
                            same_title=sum(collect.title_key(final[x]["title"]) in titles(t["seeds"])
                                           for t in tasks for x in t["targets"] if x in final))
    return counts


def main():
    with contextlib.redirect_stdout(io.StringIO()):
        papers = collect.harvest(400)
        unique_topic = len(papers)
        collect.peerread(papers)
    raw = sum(len(json.loads((collect.RAW / f"openalex-{t.replace(' ', '-')}-{page}.json").read_text())["results"]
                  [:400 - (page - 1) * collect.PAGE]) for t in collect.TOPICS for page in (1, 2))
    records = list(papers.values())
    merged, kept = collect.merge_duplicates([dict(p) for p in records])
    final = {json.loads(line)["id"]: json.loads(line) for line in (ROOT / "data/papers.jsonl").open() if line.strip()}
    groups = collections.defaultdict(list)
    for p in records:
        groups[kept[p["id"]]].append(p)
    late, per_cut, late_abstracts = [], collections.Counter(), 0
    for kid, group in groups.items():
        if len(group) < 2 or kid not in final:
            continue
        first = min(int(p["year"]) for p in group if p["year"])
        since = collections.defaultdict(lambda: 9999)
        for p in group:
            for r in p["references"]:
                since[kept.get(r, r)] = min(since[kept.get(r, r)], int(p["year"] or 9999))
        for r in final[kid]["references"]:
            if r in final and since[r] > first:
                late.append(dict(source=kid, target=r, year=first, version_year=since[r]))
                for cut in (2020, 2021, 2022):
                    per_cut[cut] += first <= cut < since[r] and int(final[r]["year"]) <= cut
        keep = max(group, key=lambda p: p["citations"] or 0)
        late_abstracts += bool(final[kid]["abstract"]) and int(keep["year"] or first) > first
    result = dict(
        steps=dict(topic_results=raw, unique_topic_records=unique_topic,
                   peerread_records=sum(p["id"].startswith("PR") for p in records),
                   peerread_openalex_works=sum(p["id"].startswith("W") and p.get("source") == "PeerRead"
                                               for p in records),
                   before_merge=len(records), groups=sum(len(g) > 1 for g in groups.values()),
                   records_in_groups=sum(len(g) for g in groups.values() if len(g) > 1),
                   removed_by_merge=len(records) - len(merged), after_merge=len(merged),
                   without_authors=len(merged) - len(final), corpus=len(final)),
        late_edges=len(late), late_edges_in_cut_graph={str(k): v for k, v in sorted(per_cut.items())},
        edges=sum(r in final for p in final.values() for r in p["references"]),
        abstracts_from_later_version=late_abstracts, targets_sharing_a_seed_title=shared_titles(final),
        edges_list=late)
    (ROOT / "artifacts/merged_versions.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "edges_list"}, indent=2))


if __name__ == "__main__":
    main()
