"""Join the conference snapshot to the recommendation corpus using recorded paper identities."""
import json

from researchlens.catalog import title_key


def read_jsonl(path):
    with path.open(encoding="utf-8") as lines:
        yield from (json.loads(line) for line in lines if line.strip())


def doi_key(value):
    return (value or "").strip().lower().removeprefix("https://doi.org/").removeprefix("http://doi.org/")


def same_paper(a, b):
    doi_a, doi_b = doi_key(a.get("doi")), doi_key(b.get("doi"))
    if doi_a and doi_b:
        if doi_a == doi_b:
            return True
        if not (doi_a.startswith("10.48550/arxiv.") or doi_b.startswith("10.48550/arxiv.")):
            return False
    key = title_key(a["title"])
    return len(key) >= 20 and key == title_key(b["title"]) and a.get("year") == b.get("year")


def resolve_references(papers, aliases):
    """Resolve local aliases while retaining references outside the corpus for coupling."""
    resolved = []
    for paper in papers:
        refs = list(dict.fromkeys(aliases.get(ref, ref) for ref in paper.get("references", [])))
        updated = dict(paper, references=refs)
        if "reference_sources" in paper:
            updated["reference_sources"] = {aliases.get(ref, ref): url for ref, url in paper["reference_sources"].items()}
        resolved.append(updated)
    return resolved


def expand_corpus(base, conference_papers, known_aliases=None):
    """Preserve existing workspace ids and merge unambiguous catalog matches.

    ID and DOI matches carry more weight than titles. Title matches require
    the same year and compatible DOI and conference metadata.
    """
    records = {paper["id"]: paper for paper in base}
    aliases = dict(known_aliases or {})
    dois, titles = {}, {}

    def index(paper, pid):
        for alias in [paper["id"], *paper.get("alternate_ids", [])]:
            if alias not in records:
                aliases.setdefault(alias, pid)
        doi = doi_key(paper.get("doi"))
        if doi:
            dois.setdefault(doi, set()).add(pid)
        title = title_key(paper["title"])
        if len(title) >= 20 and paper.get("year"):
            titles.setdefault((title, paper["year"]), set()).add(pid)

    for pid, paper in records.items():
        index(paper, pid)

    for paper in conference_papers:
        pid = paper["id"]
        if pid in records:
            matches = {pid}
        else:
            matches = set()
            for identity in [pid, *paper.get("alternate_ids", [])]:
                match = identity if identity in records else aliases.get(identity)
                if match in records:
                    matches.add(match)
        if not matches:
            matches = dois.get(doi_key(paper.get("doi")), set())
        if not matches:
            key = (title_key(paper["title"]), paper.get("year"))
            matches = {match for match in titles.get(key, ()) if same_paper(records[match], paper)
                       and (not records[match].get("conference") or not paper.get("conference")
                            or records[match]["conference"] == paper["conference"])}
        if len(matches) == 1:
            target, = matches
            current = records[target]
            fields = {field: paper[field] for field in ("abstract", "authors", "doi", "pdf_url", "conference")
                      if not current.get(field) and paper.get(field)}
            refs = list(dict.fromkeys([*current.get("references", []), *paper.get("references", [])]))
            records[target] = dict(current, **fields, references=refs,
                                   citations=max(current.get("citations") or 0, paper.get("citations") or 0))
        else:
            target = pid
            records[pid] = paper
        index(paper, target)

    aliases = {alias: pid for alias, pid in aliases.items() if alias not in records and pid in records}
    return resolve_references(records.values(), aliases), aliases
