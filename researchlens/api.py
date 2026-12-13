"""FastAPI backend. The corpus, citation graph and models live in memory; each browser profile keeps its
saved papers in SQLite."""
from __future__ import annotations

import json
import logging
import os
import secrets
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from researchlens import embedding
from researchlens.arxiv import Arxiv
from researchlens.catalog import Catalog, title_key
from researchlens.corpus import expand_corpus, read_jsonl, resolve_references
from researchlens.discovery import discovery_router
from researchlens.evaluation import results_table
from researchlens.ltr import LTRModel
from researchlens.mining import RECOMMEND_METHODS, SEARCH_METHODS, MiningEngine
from researchlens.sources import OpenAlex
from researchlens.store import Store

ROOT = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).parent / "static"


class RecommendationInput(BaseModel):
    seeds: list[str] = Field(default_factory=list, max_length=10000)
    method: Literal[RECOMMEND_METHODS] | None = None
    diversity: float = Field(default=0, ge=0, le=1)
    limit: int = Field(default=12, ge=1, le=50)


class LibraryGraphInput(BaseModel):
    seeds: list[str] = Field(default_factory=list, max_length=10000)
    suggestions: list[str] = Field(default_factory=list, max_length=50)


def bibtex(papers):
    table = {"\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "%": r"\%", "&": r"\&", "_": r"\_", "#": r"\#",
             "$": r"\$", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}

    def escape(value):
        return "".join(table.get(c, c) for c in str(value)).replace("\n", " ")

    entries = []
    for p in papers:
        fields = {"title": p["title"], "author": " and ".join(p.get("authors", [])), "year": p.get("year", ""),
                  "journal": p.get("venue", ""), "url": p.get("url", "")}
        if p.get("doi"):
            fields["doi"] = p["doi"].replace("https://doi.org/", "")
        body = ",\n".join(f"  {k} = {{{escape(v)}}}" for k, v in fields.items())
        entries.append(f"@article{{{p['id']},\n{body}\n}}")
    return "\n\n".join(entries)


def paper_vectors(papers):
    """Vectors for search by embedding, or None when the model cannot be loaded, for example offline before its first
    download, or when RESEARCHLENS_EMBEDDINGS=0. Search by words keeps working without them."""
    if os.environ.get("RESEARCHLENS_EMBEDDINGS") == "0":
        return None
    try:
        embedding.embed(["warm up"])  # loads the model, so the first query does not wait for it
        return embedding.document_vectors(papers, ROOT / "artifacts/bge.npz")[0]
    except Exception as e:  # a download, file or runtime error; the app still serves search by words
        logging.getLogger(__name__).warning("Search by embedding is unavailable: %s", e)
        return None


def load(state, data, db_path=None):
    """Everything the routes read: the corpus and its graph, the saved papers, the rankers, the catalog and the
    arXiv records."""
    path = data / "papers.jsonl"
    if not path.exists():
        raise RuntimeError("Missing corpus. Run: uv run python scripts/collect.py")
    papers = list(read_jsonl(path))
    state.benchmark_count = len(papers)
    neighborhood = data / "reading_neighborhood.jsonl"
    if neighborhood.exists():
        papers += read_jsonl(neighborhood)
    state.store = Store(db_path or os.environ.get("RESEARCHLENS_DB", ROOT / "data/researchlens.db"))
    base_ids = {p["id"] for p in papers}
    imported = [p for p in state.store.imported() if p["id"] not in base_ids]
    catalog_path = data / "conferences/papers.jsonl"
    state.expanded = catalog_path.is_file() and os.environ.get("RESEARCHLENS_EXPAND_CATALOG") != "0"
    state.workspace_aliases = {}
    if state.expanded:
        workspace, state.workspace_aliases = expand_corpus(papers + imported, read_jsonl(catalog_path),
                                                           state.store.aliases())
    else:
        workspace = resolve_references(papers + imported, state.store.aliases())
    imported_ids = {p["id"] for p in imported}
    state.store.ingest(p for p in workspace if p["id"] not in imported_ids)
    # Full-catalog embedding generation is opt-in because the shipped cache covers the benchmark.
    vectors = paper_vectors(workspace) if not state.expanded or os.environ.get("RESEARCHLENS_EMBEDDINGS") == "1" else None
    state.engine = MiningEngine(workspace, vectors)
    model = ROOT / "artifacts" / ("ltr_coupling.pkl" if state.expanded else "ltr_model.pkl")
    state.ltr = None
    if model.exists():
        try:
            state.ltr = LTRModel.load_for_serving(model)
        except Exception as exc:
            logging.getLogger(__name__).warning("Learning to rank unavailable. Install the locked dependencies: %s", exc)
    state.import_lock = threading.Lock()
    state.online = OpenAlex()
    state.live_arxiv = Arxiv()
    state.data_dir = data
    state.catalog = Catalog(Path(state.store.path).with_name("conference-catalog.sqlite"))
    state.catalog.sync(catalog_path)
    # arXiv records found by scripts/crawl_arxiv.py; shown with a paper, never fed to the rankers.
    path = data / "arxiv.jsonl"
    state.arxiv = {r["id"]: r for r in read_jsonl(path)} if path.exists() else {}
    path = data / "abstract_notes.json"
    state.abstract_notes = json.loads(path.read_text()) if path.exists() else {}
    crawl = ROOT / "artifacts/arxiv_crawl.json"
    state.arxiv_crawl = json.loads(crawl.read_text()) if crawl.exists() else None


def with_arxiv(items, arxiv):
    """Show the arXiv abstract when the snapshot has none. The rankers never see it."""
    for item in items:
        record = arxiv.get(item["id"])
        if record and not item.get("abstract"):
            item.update(abstract=record["abstract"], abstract_source="arXiv")
    return items


def with_top_cociting(items, limit=3):
    """Show up to three newest papers that cite the suggestion together with a saved paper."""
    for item in items:
        item["cociting"] = (item.get("cociting") or [])[:limit]
    return items


def with_seed_citations(items, seeds, engine):
    """Direct links to saved papers, with a bibliography link where provenance is available."""
    for item in items:
        links = []
        for seed in seeds:
            for citing, cited, direction in ((seed, item["id"], "cited_by_saved"),
                                             (item["id"], seed, "cites_saved")):
                if engine.graph.has_edge(citing, cited):
                    source = engine.by_id[citing].get("reference_sources", {}).get(cited)
                    links.append(dict(seed_id=seed, seed_title=engine.by_id[seed]["title"],
                                      direction=direction, source_url=source))
        item["direct_citations"] = links
    return items


def with_title_notes(items, seeds, engine):
    """A suggestion with the title of a saved paper is often another edition or a review of it, so it says so."""
    saved = {title_key(engine.papers[engine.pos[s]]["title"]) for s in seeds if s in engine.pos}
    for item in items:
        item["same_title_as_saved"] = title_key(item["title"]) in saved
    return items


def create_app(data_dir=None, db_path=None):
    data = Path(data_dir or os.environ.get("RESEARCHLENS_DATA", ROOT / "data"))

    @asynccontextmanager
    async def lifespan(app):
        load(app.state, data, db_path)
        yield

    app = FastAPI(title="ResearchLens", version="2.0.0", lifespan=lifespan, docs_url=None, redoc_url=None,
                  description="Recommends what to read next from a library of saved papers.")

    @app.middleware("http")
    async def session(request: Request, call_next):
        profile = request.cookies.get("rl_profile", "")
        valid = len(profile) == 64 and all(c in "0123456789abcdef" for c in profile)
        request.state.profile = profile if valid else secrets.token_hex(32)
        # Browser writes must come from this origin.
        if request.method in {"POST", "DELETE", "PUT", "PATCH"}:
            origin = request.headers.get("origin")
            if origin and origin.rstrip("/") != str(request.base_url).rstrip("/"):
                return PlainTextResponse("Cross-origin writes are disabled.", status_code=403)
        response = await call_next(request)
        if not valid:
            response.set_cookie("rl_profile", request.state.profile, httponly=True, samesite="strict",
                                max_age=60 * 60 * 24 * 365, secure=request.url.scheme == "https")
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
            "font-src 'self'; connect-src 'self'; object-src 'none'; base-uri 'self'; frame-ancestors 'none'")
        if request.url.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        else:  # the page and its scripts: revalidate every time, so a browser never runs an old app.js
            response.headers["Cache-Control"] = "no-cache"
        return response

    def engine():
        return app.state.engine

    def known(pid):
        if pid not in engine().pos:
            raise HTTPException(404, "Paper not found")
        return pid

    @app.get("/api/health")
    def health():
        return {"status": "ok", "papers": len(engine().ids), "ltr_model": app.state.ltr is not None,
                "embedding": engine().vectors is not None}

    @app.get("/api/search")
    def search(q: str = Query("", max_length=500),
               method: Literal[SEARCH_METHODS] | None = None,
               year_min: int | None = Query(None, ge=1800, le=2100), year_max: int | None = Query(None, ge=1800, le=2100),
               topic: str | None = None, venue: str | None = None, author: str | None = None,
               open_access: bool = False, offset: int = Query(0, ge=0), limit: int = Query(20, ge=1, le=100)):
        if year_min is not None and year_max is not None and year_min > year_max:
            raise HTTPException(422, "Start year must not exceed end year.")
        start = time.perf_counter()
        method = method or ("bm25_embedding" if engine().vectors is not None else "bm25")
        try:
            result = engine().search(q, method, year_min, year_max, topic, venue, open_access, offset, limit, author,
                                     one_per_title=True)
        except ValueError as e:
            raise HTTPException(422, str(e))
        result.update(elapsed_ms=round((time.perf_counter() - start) * 1000, 2), method=method, offset=offset)
        with_arxiv(result["items"], app.state.arxiv)
        return result

    @app.get("/api/papers/{pid}")
    def paper(pid: str):
        e = engine()
        p = e.by_id[known(pid)]
        arxiv = app.state.arxiv.get(pid)
        return dict(p, metrics=e.summary(e.pos[pid]), keywords=e.keywords(pid), arxiv=arxiv,
                    abstract_note=app.state.abstract_notes.get(p.get("doi")),
                    community=e.community_summary(e.communities[pid]),
                    references=[e.summary(e.pos[r]) for r in e.graph.successors(pid)],
                    cited_by=[e.summary(e.pos[r]) for r in e.graph.predecessors(pid)])

    @app.get("/api/graph")
    def graph(request: Request, paper_id: str | None = None, library: bool = False,
              limit: int = Query(70, ge=1, le=200)):
        """The citation graph around one paper, around the saved papers (library=true) or of the whole corpus."""
        try:
            if library:
                return dict(engine().subgraph(limit=limit, seeds=app.state.store.saved(request.state.profile)),
                            seeds=[p for p in app.state.store.saved(request.state.profile) if p in engine().pos])
            return engine().subgraph(paper_id, limit)
        except KeyError:
            raise HTTPException(404, "Paper not found")

    @app.post("/api/library-graph")
    def library_graph(body: LibraryGraphInput):
        e = engine()
        if any(p not in e.pos for p in [*body.seeds, *body.suggestions]):
            raise HTTPException(422, "Unknown paper")
        return e.library_graph(body.seeds, body.suggestions)

    @app.get("/api/stats")
    def stats():
        return dict(engine().stats(), benchmark_papers=app.state.benchmark_count, arxiv=app.state.arxiv_crawl)

    @app.get("/api/facets")
    def facets():
        papers = engine().papers
        return {"topics": sorted({p["collection_topic"] for p in papers}), "venues": sorted({p["venue"] for p in papers}),
                "years": sorted({p["year"] for p in papers if p.get("year")}, reverse=True)}

    @app.post("/api/recommendations")
    def recommendations(body: RecommendationInput):
        s = app.state
        e = engine()
        if any(seed not in e.pos for seed in body.seeds):
            raise HTTPException(422, "Unknown seed paper")
        # Shared outgoing references can have evidence even for a saved paper isolated in the local graph.
        isolated = bool(body.seeds) and not any(e.graph.degree(seed) for seed in body.seeds)
        cocited = bool(body.seeds) and bool(e.cociting_papers(body.seeds))
        coupled = (not body.method and bool(body.seeds) and not cocited and (s.expanded or isolated)
                   and bool(e.coupling_scores(body.seeds).any()))
        fallback = "walk" if cocited else "coupling" if coupled else "content"
        can_rank = s.ltr is not None and (not isolated or (coupled and s.ltr.uses_coupling))
        method = body.method or ("ltr" if can_rank else fallback)
        notice = None
        if coupled and method in {"ltr", "coupling"}:
            notice = "Suggestions use shared references with the saved papers."
        elif not body.method and isolated:
            notice = "Saved papers have no citation links in this collection. Suggestions use title and abstract similarity."
        elif not body.method and body.seeds and not cocited:
            notice = ("No paper in this collection cites a saved paper together with another paper, so there is no "
                      "cocitation evidence. " + ("Learning to rank uses the direct citation links, shared references and "
                      "text." if method == "ltr" else
                      "Suggestions use title and abstract similarity."))
        if body.method == "ltr" and s.ltr is None:
            raise HTTPException(422, "The learning to rank model is unavailable. Choose Automatic or another method.")
        try:
            result = e.recommend(body.seeds, body.limit, method, body.diversity, s.ltr)
        except Exception as exc:
            if method != "ltr":
                raise
            logging.getLogger(__name__).warning("Learning to rank prediction failed: %s", exc)
            s.ltr = None
            if body.method:
                raise HTTPException(503, "The learning to rank model is unavailable. Choose Automatic or another method.") from exc
            method = fallback
            notice = "Learning to rank is unavailable. Automatic ranking used another method."
            result = e.recommend(body.seeds, body.limit, method, body.diversity)
        if result.get("cold_start"):
            method = "pagerank"  # an empty library is ranked by global PageRank, whatever the method
        items = with_top_cociting(with_arxiv(result["items"], s.arxiv))
        with_seed_citations(items, dict.fromkeys(body.seeds), e)
        result = dict(result, method=method, items=with_title_notes(items, body.seeds, e))
        if notice:
            result["notice"] = notice
        return result

    @app.get("/api/library")
    def library(request: Request):
        e = engine()
        ids = [p for p in app.state.store.saved(request.state.profile) if p in e.pos]
        return {"ids": ids, "items": with_arxiv([e.summary(e.pos[p]) for p in ids], app.state.arxiv)}

    @app.post("/api/library/{pid}")
    def save(pid: str, request: Request):
        app.state.store.save(request.state.profile, known(pid))
        return {"saved": True}

    @app.delete("/api/library/{pid}")
    def remove(pid: str, request: Request):
        app.state.store.remove(request.state.profile, pid)
        return {"saved": False}

    @app.get("/api/library/export")
    def export(request: Request, format: Literal["bibtex", "json"] = "bibtex"):
        e = engine()
        papers = [e.by_id[p] for p in app.state.store.saved(request.state.profile) if p in e.by_id]
        if format == "json":
            return Response(json.dumps(papers, ensure_ascii=False, indent=2), media_type="application/json",
                            headers={"Content-Disposition": 'attachment; filename="researchlens-library.json"'})
        return Response(bibtex(papers), media_type="application/x-bibtex",
                        headers={"Content-Disposition": 'attachment; filename="researchlens-library.bib"'})

    @app.get("/api/experiments")
    def experiments():
        path = ROOT / "artifacts/results.json"
        if not path.exists():
            return {"status": "not_run", "command": "make evaluate"}
        results = json.loads(path.read_text())
        try:
            results["tests"] = results_table(ROOT / "artifacts")
        except FileNotFoundError:
            results["tests"] = []
        return results

    app.include_router(discovery_router())
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    return app


app = create_app()
