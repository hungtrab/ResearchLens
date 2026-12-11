"""The crawled conference catalog in the app: search it, and import a paper into the recommendation corpus.
An import looks the paper up on OpenAlex to get its references, so it joins the citation graph."""
import json
import time
from typing import Literal

import numpy as np
from fastapi import APIRouter, HTTPException, Query, Request
from pydantic import BaseModel, Field

from researchlens import embedding
from researchlens.catalog import CONFERENCES, title_key
from researchlens.mining import MiningEngine
from researchlens.sources import SourceUnavailable


class ImportInput(BaseModel):
    id: str = Field(min_length=1, max_length=160, pattern=r"^[A-Za-z0-9_.-]+$")
    enrich: bool = True
    source: Literal["catalog", "arxiv"] = "catalog"


def _norm_doi(value):
    return (value or "").lower().removeprefix("https://doi.org/")


def same_paper(a, b):
    doi_a, doi_b = _norm_doi(a.get("doi")), _norm_doi(b.get("doi"))
    if doi_a and doi_b:
        if doi_a == doi_b:
            return True
        # An arXiv DOI and a publisher DOI can refer to the same paper; fall through to title+year check.
        if not (doi_a.startswith("10.48550/arxiv.") or doi_b.startswith("10.48550/arxiv.")):
            return False
    key = title_key(a["title"])
    return len(key) >= 20 and key == title_key(b["title"]) and a.get("year") == b.get("year")


def resolve_references(papers, aliases):
    """Point references at the corpus id of an imported paper; stored payloads stay unchanged."""
    resolved = []
    for paper in papers:
        refs = list(dict.fromkeys(aliases.get(ref, ref) for ref in paper.get("references", [])))
        updated = dict(paper, references=refs)
        if "reference_sources" in paper:
            updated["reference_sources"] = {aliases.get(ref, ref): url for ref, url in paper["reference_sources"].items()}
        resolved.append(updated)
    return resolved


def enrich(state, paper):
    """Replace official or arXiv metadata by the matching OpenAlex record, which carries the references.
    Returns the paper to import and a warning when no match was found."""
    try:
        matches = state.online.search(paper["title"][:500])["items"]
    except SourceUnavailable:
        return paper, "Imported official metadata. Citation enrichment is currently unavailable."
    match = next((x for x in matches if same_paper(paper, x)), None)
    if not match:
        return paper, "Imported official metadata. No exact OpenAlex match was found for citation enrichment."
    conference = paper.get("conference")
    merged = dict(
        match,
        conference=conference or match.get("conference"),
        venue=paper["venue"] if conference else (match.get("venue") if match.get("venue") != "Unknown venue" else paper["venue"]),
        collection_topic=conference or paper.get("collection_topic") or match.get("collection_topic"),
        official_url=paper["url"],
        pdf_url=paper.get("pdf_url") or match.get("pdf_url"),
    )
    merged["abstract"] = merged.get("abstract") or paper.get("abstract") or ""
    return merged, None


def discovery_router():
    router = APIRouter(prefix="/api")

    def mark_imported(request, items):
        e, store = request.app.state.engine, request.app.state.store
        for p in items:
            pid = p["id"] if p["id"] in e.pos else store.imported_alias(p["id"])
            p["workspace_id"] = pid if pid in e.pos else None
        return items

    @router.get("/discovery/status")
    def status(request: Request):
        state = request.app.state
        path = state.data_dir / "conferences/manifest.json"
        manifest = json.loads(path.read_text()) if path.exists() else {}
        return dict(state.catalog.stats(), conferences=CONFERENCES, years=manifest.get("years", [2020, 2026]),
                    catalog_snapshot_present=(path.parent / "papers.jsonl").is_file(),
                    collected_at=manifest.get("collected_at"),
                    sources=[{k: v for k, v in s.items() if k != "urls"} for s in manifest.get("sources", [])],
                    workspace_papers=len(state.engine.ids), benchmark_papers=state.benchmark_count)

    @router.get("/catalog/search")
    def catalog_search(request: Request, q: str = Query("", max_length=500), conference: str | None = None,
                       year_min: int | None = Query(None, ge=1800, le=2100),
                       year_max: int | None = Query(None, ge=1800, le=2100),
                       offset: int = Query(0, ge=0), limit: int = Query(20, ge=1, le=100)):
        if conference is not None and conference not in CONFERENCES:
            raise HTTPException(422, "Unknown conference")
        if year_min is not None and year_max is not None and year_min > year_max:
            raise HTTPException(422, "Start year must not exceed end year.")
        start = time.perf_counter()
        result = request.app.state.catalog.search(q, conference, year_min, year_max, offset, limit)
        mark_imported(request, result["items"])
        return dict(result, elapsed_ms=round(1000 * (time.perf_counter() - start), 2), offset=offset)

    @router.get("/catalog/papers/{pid}")
    def catalog_paper(pid: str, request: Request):
        p = request.app.state.catalog.get(pid)
        if not p:
            raise HTTPException(404, "Paper not found in conference catalog")
        return mark_imported(request, [p])[0]

    @router.get("/arxiv/search")
    def search_arxiv(request: Request, q: str = Query(..., min_length=1, max_length=500),
                     year_min: int | None = Query(None, ge=1800, le=2100),
                     year_max: int | None = Query(None, ge=1800, le=2100),
                     offset: int = Query(0, ge=0), limit: int = Query(10, ge=1, le=25)):
        if year_min is not None and year_max is not None and year_min > year_max:
            raise HTTPException(422, "Start year must not exceed end year.")
        try:
            papers, total = request.app.state.live_arxiv.search(q, year_min, year_max, offset, limit)
        except SourceUnavailable as exc:
            raise HTTPException(503, str(exc)) from exc
        return {"items": mark_imported(request, [dict(paper) for paper in papers]), "total": total}

    @router.post("/discovery/import")
    def import_paper(body: ImportInput, request: Request):
        state = request.app.state
        existing = body.id if body.id in state.engine.pos else state.store.imported_alias(body.id)
        if existing in state.engine.pos:
            return {"id": existing, "added": False, "warning": None}
        try:
            p = state.live_arxiv.paper(body.id) if body.source == "arxiv" else state.catalog.get(body.id)
        except SourceUnavailable as exc:
            raise HTTPException(503, str(exc)) from exc
        if not p:
            message = "Paper not found on arXiv" if body.source == "arxiv" else "Paper not found in conference catalog"
            raise HTTPException(404, message)
        warning = None
        if body.enrich and p.get("source") != "OpenAlex":
            p, warning = enrich(state, p)
        # Build a new engine and swap it in only after the import is stored; imports run one at a time.
        with state.import_lock:
            e = state.engine
            duplicate = next((x for x in e.papers if x["id"] == p["id"] or same_paper(x, p)), None)
            aliases = list({body.id, p["id"], *p.get("alternate_ids", [])})
            mapping = state.store.aliases()
            target = duplicate["id"] if duplicate else p["id"]
            mapping.update(dict.fromkeys(aliases, target))
            papers, vectors = (e.papers, e.vectors) if duplicate else (e.papers + [p], e.vectors)
            if vectors is not None and not duplicate:
                vectors = np.vstack([vectors, embedding.embed([embedding.paper_text(p)])])
            new_engine = MiningEngine(resolve_references(papers, mapping), vectors)
            if duplicate:
                state.store.remember_aliases(target, aliases)
            else:
                state.store.persist_import(p, aliases)
            state.engine = new_engine
        return {"id": target, "added": not duplicate, "warning": warning, "workspace_papers": len(new_engine.ids)}

    return router
