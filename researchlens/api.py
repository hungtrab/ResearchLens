"""FastAPI backend. The corpus, citation graph and models live in memory; each browser profile keeps its
saved papers in SQLite."""
from __future__ import annotations

import json
import logging
import os
import secrets
import threading
import time
from collections import defaultdict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

import httpx
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from researchlens import embedding, rag
from researchlens.catalog import Catalog
from researchlens.decision import DecisionModel
from researchlens.discovery import discovery_router, resolve_references
from researchlens.evaluation import results_table
from researchlens.mining import RECOMMEND_METHODS, SEARCH_METHODS, MiningEngine, extract, opinion
from researchlens.reviews import deduplicate, predict, rating_label, train_model, train_rating_model
from researchlens.sources import OpenAlex
from researchlens.store import Store

ROOT = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).parent / "static"


class TextInput(BaseModel):
    text: str = Field(min_length=1, max_length=30000)


class QuestionInput(BaseModel):
    question: str = Field(min_length=3, max_length=500)


class RecommendationInput(BaseModel):
    seeds: list[str] = Field(default_factory=list, max_length=10000)
    method: Literal[RECOMMEND_METHODS] | None = None
    topic: str = Field(default="", max_length=2000)
    diversity: float = Field(default=0.15, ge=0, le=1)
    limit: int = Field(default=12, ge=1, le=50)


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().split("\n") if line.strip()]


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


def create_app(data_dir=None, db_path=None):
    data = Path(data_dir or os.environ.get("RESEARCHLENS_DATA", ROOT / "data"))

    @asynccontextmanager
    async def lifespan(app):
        state = app.state
        path = data / "papers.jsonl"
        if not path.exists():
            raise RuntimeError("Missing corpus. Run: uv run python scripts/collect.py")
        papers = read_jsonl(path)
        state.store = Store(db_path or os.environ.get("RESEARCHLENS_DB", ROOT / "data/researchlens.db"))
        state.store.ingest(papers)
        state.benchmark_count = len(papers)
        base_ids = {p["id"] for p in papers}
        imported = [p for p in state.store.imported() if p["id"] not in base_ids]
        workspace = resolve_references(papers + imported, state.store.aliases())
        state.engine = MiningEngine(workspace, paper_vectors(workspace))
        # The decision model ranks by default; a second model also reads a topic sentence.
        state.decision = state.decision_topic = None
        vectors = ROOT / "artifacts/specter.npz"
        if vectors.exists():
            for name, model in (("decision", "decision_model.pkl"), ("decision_topic", "decision_query_model.pkl")):
                if (ROOT / "artifacts" / model).exists():
                    setattr(state, name, DecisionModel.load(ROOT / "artifacts" / model, vectors))
        state.import_lock = threading.Lock()
        state.online = OpenAlex()
        state.data_dir = data
        state.catalog = Catalog(Path(state.store.path).with_name("conference-catalog.sqlite"))
        state.catalog.sync(data / "conferences/papers.jsonl")
        path = data / "reviews.jsonl"
        reviews = deduplicate(read_jsonl(path)) if path.exists() else []
        state.reviews = defaultdict(list)
        for r in reviews:
            state.reviews[r["paper_id"]].append(r)
        # arXiv records found by scripts/crawl_arxiv.py; shown with a paper, never fed to the rankers.
        path = data / "arxiv.jsonl"
        state.arxiv = {r["id"]: r for r in read_jsonl(path)} if path.exists() else {}
        crawl = ROOT / "artifacts/arxiv_crawl.json"
        state.arxiv_crawl = json.loads(crawl.read_text()) if crawl.exists() else None
        state.model = train_model(reviews)
        state.rating_model = train_rating_model(reviews)
        state.review_count = len(reviews)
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
        return response

    def engine():
        return app.state.engine

    def with_arxiv(items):
        """Show the arXiv abstract when the snapshot has none. The rankers never see it."""
        for item in items:
            record = app.state.arxiv.get(item["id"])
            if record and not item.get("abstract"):
                item.update(abstract=record["abstract"], abstract_source="arXiv")
        return items

    def known(pid):
        if pid not in engine().pos:
            raise HTTPException(404, "Paper not found")
        return pid

    @app.get("/api/health")
    def health():
        return {"status": "ok", "papers": len(engine().ids), "review_model": app.state.model is not None,
                "decision_model": app.state.decision is not None, "embedding": engine().vectors is not None,
                "answers": rag.configured()}

    @app.get("/api/search")
    def search(request: Request, q: str = Query("", max_length=500),
               method: Literal[SEARCH_METHODS] | None = None,
               year_min: int | None = Query(None, ge=1800, le=2100), year_max: int | None = Query(None, ge=1800, le=2100),
               topic: str | None = None, venue: str | None = None, author: str | None = None,
               open_access: bool = False, offset: int = Query(0, ge=0), limit: int = Query(20, ge=1, le=100)):
        if year_min is not None and year_max is not None and year_min > year_max:
            raise HTTPException(422, "Start year must not exceed end year.")
        start = time.perf_counter()
        method = method or ("bm25_embedding" if engine().vectors is not None else "hybrid")
        try:
            result = engine().search(q, method, year_min, year_max, topic, venue, open_access, offset, limit, author)
        except ValueError as e:
            raise HTTPException(422, str(e))
        result.update(elapsed_ms=round((time.perf_counter() - start) * 1000, 2), method=method, offset=offset)
        with_arxiv(result["items"])
        if q.strip():
            app.state.store.remember(request.state.profile, q)
        return result

    @app.get("/api/papers/{pid}")
    def paper(pid: str):
        e = engine()
        p = e.by_id[known(pid)]
        arxiv = app.state.arxiv.get(pid)
        abstract = p.get("abstract") or (arxiv or {}).get("abstract", "")
        return dict(p, metrics=e.summary(e.pos[pid]), keywords=e.keywords(pid), arxiv=arxiv,
                    entities=extract(p["title"] + " " + abstract),
                    references=[e.summary(e.pos[r]) for r in e.graph.successors(pid)],
                    cited_by=[e.summary(e.pos[r]) for r in e.graph.predecessors(pid)],
                    review_count=len(app.state.reviews[pid]))

    @app.get("/api/papers/{pid}/reviews")
    def paper_reviews(pid: str):
        items = [dict(r, observed_label=rating_label(r["rating"]), analysis=opinion(r["text"]),
                      prediction=predict(app.state.model, r["text"], app.state.rating_model))
                 for r in app.state.reviews[known(pid)]]
        return {"items": items,
                "note": "Reviewer opinions are subjective. Predicted polarity is not a quality or acceptance judgment."}

    @app.get("/api/reviews")
    def reviews(limit: int = Query(20, ge=1, le=100), offset: int = Query(0, ge=0)):
        rows = [r for rs in app.state.reviews.values() for r in rs]
        items = [dict(r, title=engine().by_id[r["paper_id"]]["title"], observed_label=rating_label(r["rating"]))
                 for r in rows[offset:offset + limit]]
        return {"total": len(rows), "items": items}

    @app.post("/api/opinion")
    def analyze(body: TextInput):
        return dict(opinion(body.text), prediction=predict(app.state.model, body.text, app.state.rating_model))

    @app.post("/api/extract")
    def extraction(body: TextInput):
        return extract(body.text)

    @app.get("/api/graph")
    def graph(paper_id: str | None = None, limit: int = Query(70, ge=1, le=200)):
        try:
            return engine().subgraph(paper_id, limit)
        except KeyError:
            raise HTTPException(404, "Paper not found")

    @app.get("/api/stats")
    def stats():
        return dict(engine().stats(), reviews=app.state.review_count, benchmark_papers=app.state.benchmark_count,
                    arxiv=app.state.arxiv_crawl)

    @app.get("/api/facets")
    def facets():
        papers = engine().papers
        return {"topics": sorted({p["collection_topic"] for p in papers}), "venues": sorted({p["venue"] for p in papers}),
                "years": sorted({p["year"] for p in papers if p.get("year")}, reverse=True)}

    @app.post("/api/recommendations")
    def recommendations(body: RecommendationInput):
        topic = body.topic.strip()
        if not body.seeds and topic:  # an empty library and a question: search, then cocitation from the best hits
            return {"cold_start": True, "question": True,
                    "items": with_arxiv(rag.starting_points(engine(), topic, body.limit))}
        model = app.state.decision_topic if topic and app.state.decision_topic else app.state.decision
        method = body.method or ("decision" if model else "fusion")
        try:
            result = engine().recommend(body.seeds, body.limit, method, body.diversity, model,
                                        topic if model is app.state.decision_topic else None)
        except ValueError as e:
            raise HTTPException(422, str(e))
        with_arxiv(result["items"])
        return result

    @app.post("/api/answer")
    def answer(body: QuestionInput):
        if not rag.configured():
            raise HTTPException(503, "Set LLM_BASE_URL, LLM_API_KEY and LLM_MODEL to get written answers.")
        try:
            result = rag.answer(engine(), body.question)
        except (RuntimeError, httpx.HTTPError) as e:
            raise HTTPException(502, f"The language model did not answer: {type(e).__name__}")
        with_arxiv(result["papers"])
        return result

    @app.get("/api/library")
    def library(request: Request):
        e = engine()
        ids = [p for p in app.state.store.saved(request.state.profile) if p in e.pos]
        return {"ids": ids, "items": with_arxiv([e.summary(e.pos[p]) for p in ids]),
                "history": app.state.store.history(request.state.profile)}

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

    @app.get("/docs", include_in_schema=False)
    def docs():
        return FileResponse(STATIC / "api-docs.html")

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    return app


app = create_app()
