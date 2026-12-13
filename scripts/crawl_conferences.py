"""Crawl the paper lists of eight AI conferences from their official sites, and AAAI from OpenAlex.

Each site gets its own wrapper: the plain HTML paper list of the ICLR and NeurIPS virtual sites, the HTML proceedings
pages of ICML on PMLR and of CVPR on CVF Open Access, and the XML files of the ACL Anthology for ACL, EMNLP and NAACL.
OpenAlex adds abstracts and identifiers. Every response is cached, so a second run sends no request. Before a live
request the crawler reads the host's robots.txt and skips what it disallows. It downloads no PDF, and an edition with
no published records is recorded as such, never invented.

Run: uv run python scripts/crawl_conferences.py --from-year 2020 --to-year 2026
"""
import argparse
import concurrent.futures
import gzip
import hashlib
import html
import json
import os
import re
import time
import uuid
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from functools import partial
from html.parser import HTMLParser
from pathlib import Path
from urllib import robotparser
from urllib.parse import urljoin, urlsplit

import httpx

from researchlens.catalog import CONFERENCES, title_key
from researchlens.sources import SOURCES, WORK_FIELDS, normalize_work

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/conferences"
RAW = OUT / "raw"
AGENT = "ResearchLens/1.2 (university research metadata indexing)"
VOID_TAGS = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track",
             "wbr"}
SCOPE = ("All records returned by the official paper lists and by exhausted OpenAlex cursors of the conference sources "
         "in the selected years. Coverage is not a claim that every accepted paper is indexed; editions without "
         "published records and failed sources are listed. Pages that robots.txt disallows are skipped. No PDF "
         "download. Exact normalized title deduplication within conference and year; OpenAlex IDs kept when matched.")
ROBOTS = {}


class Node:
    """An HTML element: its tag, its attributes and its children, which are nodes or text."""

    def __init__(self, tag="", attrs=None):
        self.tag = tag
        self.attrs = dict(attrs or [])
        self.children = []

    def text(self):
        return "".join(c.text() if isinstance(c, Node) else c for c in self.children)

    def find(self, tag=None, cls=None):
        """Every descendant with this tag and CSS class, in document order."""
        for child in self.children:
            if isinstance(child, Node):
                if (tag is None or child.tag == tag) and (cls is None or cls in child.attrs.get("class", "").split()):
                    yield child
                yield from child.find(tag, cls)


class DOM(HTMLParser):
    """A small, tolerant HTML tree builder, enough for proceedings pages."""

    def __init__(self, text):
        super().__init__(convert_charrefs=True)
        self.root = Node()
        self.stack = [self.root]
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        node = Node(tag, attrs)
        self.stack[-1].children.append(node)
        if tag not in VOID_TAGS:
            self.stack.append(node)

    def handle_endtag(self, tag):
        for i in range(len(self.stack) - 1, 0, -1):
            if self.stack[i].tag == tag:
                self.stack = self.stack[:i]
                break

    def handle_data(self, data):
        self.stack[-1].children.append(data)


def allowed(url):
    """Whether the host's robots.txt lets this crawler fetch the URL. Read once per host. No robots.txt allows all,
    a 401 or 403 answer disallows all. Python's parser matches path prefixes and does not expand * inside a path."""
    parts = urlsplit(url)
    site = f"{parts.scheme}://{parts.netloc}"
    if site not in ROBOTS:
        rules = robotparser.RobotFileParser()
        response = httpx.get(site + "/robots.txt", headers={"User-Agent": AGENT}, timeout=30, follow_redirects=True)
        if response.status_code in (401, 403):
            rules.disallow_all = True
        elif 400 <= response.status_code < 500:
            rules.allow_all = True
        else:
            response.raise_for_status()
            rules.parse(response.text.splitlines())
        ROBOTS[site] = rules
    return ROBOTS[site].can_fetch(AGENT, url)


def fetch(url):
    """The text at the URL, from the cache when it was fetched before. Retries 429 and 5xx answers with backoff."""
    RAW.mkdir(parents=True, exist_ok=True)
    cache = RAW / (hashlib.sha256(url.encode()).hexdigest() + ".gz")
    if cache.exists():
        return gzip.decompress(cache.read_bytes()).decode("utf-8")
    if not allowed(url):
        raise PermissionError(f"robots.txt disallows {url}")
    headers = {"User-Agent": AGENT}
    if url.startswith("https://api.openalex.org/") and os.getenv("OPENALEX_API_KEY"):
        headers["Authorization"] = "Bearer " + os.environ["OPENALEX_API_KEY"]
    for attempt in range(3):
        try:
            response = httpx.get(url, headers=headers, timeout=90, follow_redirects=True)
            if response.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                time.sleep(2 ** attempt)
                continue
            response.raise_for_status()
            content = response.content
            if response.status_code != 200 or b"anubis_challenge" in content[:15000]:
                raise ValueError("Source requires interactive access")  # an anti-bot page: stop, do not get around it
            temp = cache.with_suffix("." + uuid.uuid4().hex + ".tmp")
            temp.write_bytes(gzip.compress(content))
            temp.replace(cache)
            return content.decode("utf-8")
        except httpx.TransportError:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
    raise RuntimeError("Retry budget exhausted")


def base(conference, year, id, title, url, **extra):
    """A catalog record with the fields every source has; each source fills in the rest."""
    return dict(id=id, title=html.unescape(title).strip(), abstract="", year=year, authors=[],
                venue=f"{conference} {year}", doi=None, url=url, pdf_url=None, open_access=True, topics=[conference],
                collection_topic=conference, citations=0, references=[], source="Official proceedings",
                conference=conference, **extra)


def virtual(conference, year):
    """ICLR and NeurIPS: the plain HTML list that the papers page of the virtual site keeps for browsers without
    JavaScript. The JSON behind the page lies under /static, which robots.txt disallows, so the list gives titles and
    links only. OpenAlex fills in authors and abstracts where it has the paper."""
    domain = "iclr.cc" if conference == "ICLR" else "neurips.cc"
    page = f"https://{domain}/virtual/{year}/papers.html"
    papers = {}
    for path, title in re.findall(r'<li>\s*<a href="(/virtual/\d{4}/poster/\d+)"\s*>([^<]+)</a>\s*</li>', fetch(page)):
        url = urljoin(page, path)
        record = base(conference, year, f"{conference}-{year}-{hashlib.sha1(url.encode()).hexdigest()[:20]}", title, url)
        record.update(source=f"{conference} official program", metadata_url=page)
        papers[url] = record
    if not papers:
        raise ValueError("No paper list published on the papers page")
    return list(papers.values()), [page]


def pmlr(year):
    """ICML: the volume page on PMLR. The volume number comes from the series index rather than a guess."""
    home = DOM(fetch("https://proceedings.mlr.press/")).root
    matches = [a for a in home.find("a")
               if (f"ICML {year}" in a.text() or f"Machine Learning {year}" in a.text())
               and re.search(r"v\d+", a.attrs.get("href", ""))]
    known = {2020: 119, 2021: 139, 2022: 162, 2023: 202, 2024: 235, 2025: 267, 2026: 306}
    if matches:
        url = urljoin("https://proceedings.mlr.press/", matches[0].attrs["href"])
    else:
        url = f"https://proceedings.mlr.press/v{known[year]}/"
    dom = DOM(fetch(url)).root
    heading = " ".join(x.text() for x in dom.find("title"))
    if "Machine Learning" not in heading and "ICML" not in heading:
        raise ValueError("Volume is not confirmed as ICML")
    result = []
    for row in dom.find("div", "paper"):
        title = next(row.find("p", "title"), None)
        authors = next(row.find("span", "authors"), None)
        links = list(row.find("a"))
        abstract_link = next((a.attrs.get("href") for a in links if a.text().strip() == "abs"), None)
        if title is None or not abstract_link:
            continue
        key = urlsplit(abstract_link).path.strip("/").replace("/", "-").removesuffix(".html")
        record = base("ICML", year, "PMLR-" + key, title.text(), abstract_link)
        names = (authors.text() if authors else "").replace("\xa0", " ").split(",")
        record.update(authors=[x.strip() for x in names if x.strip()],
                      pdf_url=next((a.attrs.get("href") for a in links if a.text().strip() == "Download PDF"), None),
                      source="PMLR", metadata_url=url)
        result.append(record)
    if not result:
        raise ValueError("No ICML papers found in volume")
    return result, [url]


def acl_name(author):
    """First and last name of an ACL Anthology author. The element can also hold an affiliation, which is not part
    of the name."""
    return " ".join(" ".join(author.findtext(part) or "" for part in ("first", "last")).split())


def anthology(conference, year, tree):
    """ACL, EMNLP and NAACL: the XML files of the ACL Anthology, pinned to one commit of its repository."""
    prefix, slug = f"data/xml/{year}.", conference.lower()
    paths = [x["path"] for x in tree["tree"] if x["path"] in (f"{prefix}{slug}.xml", f"{prefix}findings.xml")]
    result, urls = [], []
    for path in paths:
        url = f"https://raw.githubusercontent.com/acl-org/acl-anthology/{tree['sha']}/{path}"
        urls.append(url)
        root = ET.fromstring(fetch(url))
        collection = root.attrib["id"]
        for volume in root.findall("volume"):
            if collection.endswith(".findings") and volume.attrib.get("id") != slug:
                continue
            for paper in volume.findall("paper"):
                if paper.attrib.get("id") == "0":  # front matter
                    continue
                pid = f"{collection}-{volume.attrib['id']}.{paper.attrib['id']}"
                title = paper.find("title")
                if title is None:
                    continue
                record = base(conference, year, "ACL-" + pid, "".join(title.itertext()),
                              f"https://aclanthology.org/{pid}/")
                abstract, doi = paper.find("abstract"), paper.findtext("doi")
                record.update(authors=[acl_name(a) for a in paper.findall("author")],
                              abstract="".join(abstract.itertext()) if abstract is not None else "",
                              doi="https://doi.org/" + doi if doi else None,
                              pdf_url=f"https://aclanthology.org/{pid}.pdf", source="ACL Anthology",
                              metadata_url=url, track=volume.attrib["id"])
                result.append(record)
    return result, urls


def cvf(year):
    """CVPR: the CVF Open Access index. In 2020 the index links one page per conference day."""
    url = f"https://openaccess.thecvf.com/CVPR{year}" + ("" if year == 2020 else "?day=all")
    markup = fetch(url)
    urls = [url]
    if not re.search(r'<dt\s+class=["\']ptitle["\']>', markup):
        days = list(dict.fromkeys(urljoin(url, a.attrs["href"]) for a in DOM(markup).root.find("a")
                                  if re.fullmatch(r"CVPR2020\.py\?day=2020-06-\d{2}", a.attrs.get("href", ""))))
        if days:
            markup = "\n".join(fetch(day) for day in days)
            urls += days
    result = []
    for piece in re.split(r'<dt\s+class=["\']ptitle["\']>', markup)[1:]:
        dom = DOM(piece).root
        link = next((a for a in dom.find("a") if "/html/" in a.attrs.get("href", "")), None)
        if not link:
            continue
        paper_url = urljoin(url, link.attrs["href"])
        record = base("CVPR", year, "CVF-" + hashlib.sha1(paper_url.encode()).hexdigest()[:20], link.text(), paper_url)
        record.update(authors=[a.attrs.get("value", "") for a in dom.find("input")
                               if a.attrs.get("name") == "query_author"],
                      pdf_url=next((urljoin(url, a.attrs["href"]) for a in dom.find("a")
                                    if a.attrs.get("href", "").endswith("_paper.pdf")), None),
                      source="CVF Open Access", metadata_url=url)
        result.append(record)
    if not result:
        raise ValueError("No CVPR paper entries published in the index")
    return list({p["id"]: p for p in result}.values()), urls


def openalex(conference, start, end):
    """Every work of the conference's OpenAlex sources in the years, page by page with the API cursor."""
    rows, urls, cursor, seen = [], [], "*", set()
    while cursor:
        params = {"filter": f"primary_location.source.id:{'|'.join(SOURCES[conference])},"
                            f"publication_year:{start}-{end}",
                  "select": WORK_FIELDS, "per-page": 200, "cursor": cursor}
        url = str(httpx.URL("https://api.openalex.org/works", params=params))
        data = json.loads(fetch(url))
        urls.append(url)
        for work in data["results"]:
            if not work.get("title"):
                continue
            record = normalize_work(work)
            record.update(conference=conference, collection_topic=conference,
                          metadata_url="https://api.openalex.org/works/" + record["id"])
            rows.append(record)
        print(f"OpenAlex {conference}: {len(rows)}/{data['meta']['count']}", flush=True)
        if not data["results"]:
            break
        cursor = data["meta"].get("next_cursor")
        if cursor in seen:
            raise ValueError("Source repeated its cursor")
        seen.add(cursor)
        time.sleep(0.2)
    return rows, urls


SYMBOLS = {"circ": "°", "infty": "∞", "times": "×", "sharp": "♯", "ell": "ℓ", "alpha": "α", "beta": "β",
           "gamma": "γ", "delta": "δ", "epsilon": "ε", "lambda": "λ", "mu": "μ", "pi": "π", "sigma": "σ", "tau": "τ",
           "theta": "θ", "phi": "φ", "pm": "±", "cdot": "·", "rightarrow": "→"}
SYMBOL = re.compile(r"\\(" + "|".join(sorted(SYMBOLS, key=len, reverse=True)) + ")")


def plain_title(title):
    """A title without LaTeX: "\\textit{GeoHard}" gives "GeoHard", "$K$-means" "K-means", "360^{\\circ}" "360°"."""
    title = re.sub(r"\$([^$]*)\$", r"\1", title)  # math mode
    title = SYMBOL.sub(lambda m: SYMBOLS[m.group(1)], title)
    title = re.sub(r"\\([&%#])", r"\1", title)  # escaped characters
    title = re.sub(r"\\[A-Za-z]+|\\.", "", title)  # other commands, accents and spaces
    return " ".join(re.sub(r"[{}^_]", "", title).split())


def merge_records(groups):
    """One record per conference, year and normalized title. OpenAlex records come first, so their IDs stay and their
    references remain resolvable; an official record adds its venue name, its link and any field still missing."""
    records, identities = {}, {}
    ordered = sorted((p for group in groups for p in group), key=lambda p: (p["source"] != "OpenAlex", p["id"]))
    for p in ordered:
        p["title"] = plain_title(p["title"])
        identity = (p["conference"], p["year"], title_key(p["title"]))
        key = identities.get(identity)
        if key:
            old = records[key]
            old.setdefault("alternate_ids", [])
            if p["id"] != key and p["id"] not in old["alternate_ids"]:
                old["alternate_ids"].append(p["id"])
            old.setdefault("provenance_urls", [old.get("metadata_url", old["url"])])
            if p.get("metadata_url") and p["metadata_url"] not in old["provenance_urls"]:
                old["provenance_urls"].append(p["metadata_url"])
            for field in ["abstract", "authors", "doi", "pdf_url"]:
                if not old.get(field) and p.get(field):
                    old[field] = p[field]
            if p["source"] != "OpenAlex":
                old.update(venue=f"{p['conference']} {p['year']}", official_url=p["url"], track=p.get("track"))
        elif p["id"] not in records:  # the same event can repeat in a program
            records[p["id"]] = p
            identities[identity] = p["id"]
    return sorted(records.values(), key=lambda p: (p["conference"], p["year"], p["id"]))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--from-year", type=int, default=2020)
    parser.add_argument("--to-year", type=int, default=2026)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if not 2020 <= args.from_year <= args.to_year <= 2026:
        parser.error("The site wrappers cover 2020 to 2026")
    OUT.mkdir(parents=True, exist_ok=True)
    tree = json.loads(fetch("https://api.github.com/repos/acl-org/acl-anthology/git/trees/master?recursive=1"))
    if tree.get("truncated"):
        raise RuntimeError("ACL repository index is truncated")
    years = range(args.from_year, args.to_year + 1)
    jobs = []
    for c in CONFERENCES:
        jobs.append((c, None, "OpenAlex", partial(openalex, c, args.from_year, args.to_year)))
        if c == "AAAI":  # no wrapper for the AAAI proceedings; OpenAlex only
            continue
        for y in years:
            if c in ("ICLR", "NeurIPS"):
                collect = partial(virtual, c, y)
            elif c == "ICML":
                collect = partial(pmlr, y)
            elif c == "CVPR":
                collect = partial(cvf, y)
            else:
                collect = partial(anthology, c, y, tree)
            jobs.append((c, y, "Official", collect))

    def run(job):
        conference, year, source, collect = job
        try:
            rows, urls = collect()
            return rows, dict(conference=conference, year=year, source=source,
                              status="fetched" if rows else "no_published_records", records=len(rows), urls=urls)
        except Exception as exc:  # one failing source must not stop the others; the manifest lists it
            return [], dict(conference=conference, year=year, source=source, status="unavailable", records=0,
                            error=str(exc)[:400])

    groups, statuses = [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        for rows, status in pool.map(run, jobs):
            groups.append(rows)
            statuses.append(status)
            print(json.dumps({k: v for k, v in status.items() if k != "urls"}), flush=True)
            (OUT / "progress.json").write_text(json.dumps(statuses, indent=2))
    records = merge_records(groups)
    target = OUT / "papers.jsonl"
    temp = target.with_suffix(".tmp")
    temp.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in records))
    temp.replace(target)
    coverage = [dict(conference=c, year=y, papers=sum(p["conference"] == c and p["year"] == y for p in records))
                for c in CONFERENCES for y in years]
    manifest = dict(collected_at=datetime.now(timezone.utc).isoformat(), years=[args.from_year, args.to_year],
                    papers=len(records), sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                    acl_commit=tree["sha"], coverage=coverage, sources=statuses, scope=SCOPE)
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print("TOTAL", len(records), flush=True)


if __name__ == "__main__":
    main()
