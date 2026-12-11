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

from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from researchlens import citations, embedding
from researchlens.arxiv import Arxiv
from researchlens.catalog import Catalog, title_key
from researchlens.discovery import discovery_router, resolve_references
from researchlens.evaluation import results_table
from researchlens.ltr import LTRModel
from researchlens.mining import RECOMMEND_METHODS, SEARCH_METHODS, MiningEngine
from researchlens.reviews import (LABELS, deduplicate, opinion, rating_label, review_prediction, train_model, train_rating_model,
                                  uncut_sentences)
from researchlens.sources import OpenAlex
from researchlens.store import Store

ROOT = Path(__file__).resolve().parents[1]
STATIC = Path(__file__).parent / "static"


class TextInput(BaseModel):
    text: str = Field(min_length=1, max_length=30000)


class RecommendationInput(BaseModel):
    seeds: list[str] = Field(default_factory=list, max_length=10000)
    method: Literal[RECOMMEND_METHODS] | None = None
    diversity: float = Field(default=0, ge=0, le=1)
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


def load(state, data, db_path=None):
    """Everything the routes read: the corpus and its graph, the saved papers, the rankers, the reviews, the
    arXiv records and the citation sentences."""
    path = data / "papers.jsonl"
    if not path.exists():
        raise RuntimeError("Missing corpus. Run: uv run python scripts/collect.py")
    papers = read_jsonl(path)
    state.benchmark_count = len(papers)
    neighborhood = data / "reading_neighborhood.jsonl"
    if neighborhood.exists():
        papers += read_jsonl(neighborhood)
    state.store = Store(db_path or os.environ.get("RESEARCHLENS_DB", ROOT / "data/researchlens.db"))
    state.store.ingest(papers)
    base_ids = {p["id"] for p in papers}
    imported = [p for p in state.store.imported() if p["id"] not in base_ids]
    workspace = resolve_references(papers + imported, state.store.aliases())
    state.engine = MiningEngine(workspace, paper_vectors(workspace))
    # The learning to rank model ranks by default. Without the trained model the walk does.
    model = ROOT / "artifacts/ltr_model.pkl"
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
    state.catalog.sync(data / "conferences/papers.jsonl")
    path = data / "reviews.jsonl"
    reviews = deduplicate(read_jsonl(path)) if path.exists() else []
    state.reviews = defaultdict(list)
    for r in reviews + neurips_reviews(data / "neurips_reviews.jsonl"):
        state.reviews[r["paper_id"]].append(r)
    # Labels of the aspect sentences of PeerRead reviews, from scripts/evaluate_review_sections.py.
    path = data / "review_sentence_labels.json"
    state.sentence_labels = json.loads(path.read_text()) if path.exists() else {}
    # arXiv records found by scripts/crawl_arxiv.py; shown with a paper, never fed to the rankers.
    path = data / "arxiv.jsonl"
    state.arxiv = {r["id"]: r for r in read_jsonl(path)} if path.exists() else {}
    path = data / "abstract_notes.json"
    state.abstract_notes = json.loads(path.read_text()) if path.exists() else {}
    crawl = ROOT / "artifacts/arxiv_crawl.json"
    state.arxiv_crawl = json.loads(crawl.read_text()) if crawl.exists() else None
    citation_path = data / "citation_contexts.jsonl"
    state.citation_contexts_loaded = citation_path.is_file()
    state.sentences = citations.load(citation_path, state.engine.by_id)
    state.model = train_model(reviews)
    state.rating_model = train_rating_model(reviews)
    state.review_count = len(reviews)


def neurips_reviews(path):
    """The NeurIPS 2020 reviews of corpus papers, from scripts/crawl_neurips_reviews.py. They have sections and no
    score."""
    rows = read_jsonl(path) if path.exists() else []
    return [dict(id=f"{row['hash']}-{n}", paper_id=row["paper_id"], rating=None, sections=review,
                 text="\n".join(review.values()), source="NeurIPS 2020", source_url=row["url"])
            for row in rows if row["paper_id"] for n, review in enumerate(row["reviews"], 1)]


def observed_label(review):
    return rating_label(review["rating"]) if review["rating"] is not None else None


def with_arxiv(items, arxiv):
    """Show the arXiv abstract when the snapshot has none. The rankers never see it."""
    for item in items:
        record = arxiv.get(item["id"])
        if record and not item.get("abstract"):
            item.update(abstract=record["abstract"], abstract_source="arXiv")
    return items


def with_reviews(items, reviews):
    """How many reviews a suggested paper has, and how many of each label by the reviewers' own scores. The
    classifier only labels a text that has no score, a pasted review."""
    for item in items:
        mine = reviews.get(item["id"], [])
        by_score = [rating_label(r["rating"]) for r in mine if r["rating"] is not None]
        item["review_count"] = len(mine)
        item["review_labels"] = {label: by_score.count(label) for label in LABELS if label in by_score}
    return items


def with_citations(items, sentences):
    """Three papers of the evidence, each with its first whole sentence about the suggestion in the order of
    citations.telling. Papers come in the order of their sentences, and those without one last. Also counts the
    citation sentences of each label that the suggestion has."""
    for item in items:
        said = sentences.get(item["id"], [])
        first = {}
        for s in (s for s in said if s["readable"]):
            first.setdefault(s["paper_id"], dict(text=s["text"], label=s["label"]))
        place = {pid: i for i, pid in enumerate(first)}
        evidence = sorted(item.get("cociting") or [], key=lambda c: place.get(c["paper_id"], len(place)))
        item["cociting"] = [dict(c, sentence=first.get(c["paper_id"])) for c in evidence[:3]]
        item["citation_labels"] = citation_labels(said)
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


def citation_labels(said):
    labels = [s["label"] for s in said]
    return {label: labels.count(label) for label in citations.LABELS if label in labels}


def citation_sentences(said, papers):
    """What the corpus papers that cite a paper say about it, in the order of citations.telling."""
    return [dict(s, title=papers[s["paper_id"]]["title"], year=papers[s["paper_id"]].get("year"))
            for s in said if s["paper_id"] in papers]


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
        return response

    def engine():
        return app.state.engine

    def known(pid):
        if pid not in engine().pos:
            raise HTTPException(404, "Paper not found")
        return pid

    @app.get("/api/health")
    def health():
        return {"status": "ok", "papers": len(engine().ids), "review_model": app.state.model is not None,
                "ltr_model": app.state.ltr is not None, "embedding": engine().vectors is not None}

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
        said = app.state.sentences.get(pid, [])
        return dict(p, metrics=e.summary(e.pos[pid]), keywords=e.keywords(pid), arxiv=arxiv,
                    abstract_note=app.state.abstract_notes.get(p.get("doi")),
                    citation_contexts_loaded=app.state.citation_contexts_loaded,
                    community=e.community_summary(e.communities[pid]),
                    references=[e.summary(e.pos[r]) for r in e.graph.successors(pid)],
                    cited_by=[e.summary(e.pos[r]) for r in e.graph.predecessors(pid)],
                    review_count=len(app.state.reviews[pid]), citation_sentences=citation_sentences(said, e.by_id),
                    citation_labels=citation_labels(said))

    @app.get("/api/papers/{pid}/reviews")
    def paper_reviews(pid: str):
        items = []
        for r in app.state.reviews[known(pid)]:
            analysis = opinion(r["text"])
            labels, uncut = app.state.sentence_labels.get(r["id"], {}), uncut_sentences(r["text"])
            analysis["evidence"] = [dict(f, label=labels.get(f["text"])) for f in analysis["evidence"]
                                    if f["text"] in uncut]
            items.append(dict(r, observed_label=observed_label(r), analysis=analysis))
        return {"items": items}

    @app.get("/api/reviews")
    def reviews(limit: int = Query(20, ge=1, le=100), offset: int = Query(0, ge=0)):
        rows = [r for rs in app.state.reviews.values() for r in rs]
        items = [dict(r, title=engine().by_id[r["paper_id"]]["title"], observed_label=observed_label(r))
                 for r in rows[offset:offset + limit]]
        return {"total": len(rows), "items": items}

    @app.post("/api/opinion")
    def analyze(body: TextInput):
        prediction, notice = review_prediction(app.state.model, body.text, app.state.rating_model)
        return dict(opinion(body.text), prediction=prediction, prediction_notice=notice)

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
        s = app.state
        e = engine()
        if any(seed not in e.pos for seed in body.seeds):
            raise HTTPException(422, "Unknown seed paper")
        # Saved papers without any citation link leave only their text, so Automatic ranks by content. Learning to rank
        # also reads direct links and shared references, and on single saved papers of the 2026 test that have links
        # but no cocitation it beat content, so it stays the default there. The walk needs a paper that cites a saved
        # paper together with another one; without the model and without such a paper Automatic ranks by content.
        isolated = bool(body.seeds) and not any(e.graph.degree(seed) for seed in body.seeds)
        cocited = bool(body.seeds) and bool(e.cociting_papers(body.seeds))
        fallback = "walk" if cocited else "content"
        method = body.method or ("content" if isolated else "ltr" if s.ltr is not None else fallback)
        notice = None
        if not body.method and isolated:
            notice = "Saved papers have no citation links in this collection. Suggestions use title and abstract similarity."
        elif not body.method and body.seeds and not cocited:
            notice = ("No paper in this collection cites a saved paper together with another paper, so there is no "
                      "cocitation evidence. " + ("Learning to rank uses the direct citation links, shared references and "
                      "text. Choose Content to rank by title and abstract only." if method == "ltr" else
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
        items = with_citations(with_reviews(with_arxiv(result["items"], s.arxiv), s.reviews), s.sentences)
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
