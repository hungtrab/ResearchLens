import json

import pytest
from fastapi.testclient import TestClient

from researchlens.api import create_app
from researchlens.evaluation import METHODS


def test_lifespan_health_headers_and_frontend(client):
    response = client.get("/api/health")
    health = response.json()
    assert health == {"status": "ok", "papers": 6, "ltr_model": True, "embedding": True}
    assert response.headers["Cache-Control"] == "no-store"
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert "frame-ancestors 'none'" in response.headers["Content-Security-Policy"]
    assert "HttpOnly" in response.headers["set-cookie"]
    assert "SameSite=strict" in response.headers["set-cookie"]
    assert len(client.cookies["rl_profile"]) == 64
    page = client.get("/")
    assert page.status_code == 200 and "ResearchLens" in page.text


@pytest.mark.parametrize("params", [
    {"method": "unknown"}, {"limit": 0}, {"limit": 101}, {"offset": -1},
    {"year_min": 2021, "year_max": 2018}, {"year_min": 1799},
    {"q": "x" * 501}, {"q": '"unterminated'},
])
def test_search_validation(client, params):
    assert client.get("/api/search", params=params).status_code == 422


def test_search_detail_graph_and_facets_are_consistent(client):
    response = client.get("/api/search", params={"q": "graph AND retrieval", "method": "bm25"})
    assert response.status_code == 200
    result = response.json()
    assert result["total"] == 1 and result["items"][0]["id"] == "P4"
    assert result["elapsed_ms"] >= 0
    detail = client.get("/api/papers/P1").json()
    assert [p["id"] for p in detail["references"]] == ["P3"]
    assert [p["id"] for p in detail["cited_by"]] == ["P2"]
    assert detail["keywords"]
    graph = client.get("/api/graph", params={"paper_id": "P1", "limit": 3}).json()
    assert {n["id"] for n in graph["nodes"]} == {"P1", "P2", "P3"}
    facets = client.get("/api/facets").json()
    assert facets["years"] == [2022, 2021, 2020, 2019, 2018, 2017]
    assert "SIGIR" in facets["venues"] and "graphs" in facets["topics"]
    stats = client.get("/api/stats").json()
    assert stats["papers"] == 6 and stats["edges"] == 5


@pytest.mark.parametrize("endpoint", ["/api/papers/unknown", "/api/graph?paper_id=unknown"])
def test_missing_paper_returns_404(client, endpoint):
    assert client.get(endpoint).status_code == 404


@pytest.mark.parametrize("body", [{"seeds": ["missing"]}, {"method": "unknown"}, {"diversity": -0.1}, {"diversity": 1.1}, {"limit": 0}, {"limit": 51}, {"seeds": ["P1"] * 10001}])
def test_recommendation_validation(client, body):
    assert client.post("/api/recommendations", json=body).status_code == 422


def test_api_recommendation_and_coldstart(client):
    result = client.post("/api/recommendations", json={"seeds": ["P1"], "method": "content", "diversity": 0, "limit": 3}).json()
    assert not result["cold_start"] and result["items"][0]["id"] == "P2"
    assert len(result["items"]) == 3
    assert all(p["id"] != "P1" for p in result["items"])
    cold = client.post("/api/recommendations", json={}).json()
    assert cold["cold_start"] and cold["method"] == "pagerank"


def test_library_export_and_session_isolation(client, app_config):
    assert client.get("/api/library").json()["ids"] == []
    assert client.post("/api/library/P6").json() == {"saved": True}
    assert client.post("/api/library/P6").status_code == 200
    assert client.get("/api/library").json()["ids"] == ["P6"]
    export = client.get("/api/library/export", params={"format": "json"})
    assert json.loads(export.text)[0]["id"] == "P6"
    assert "attachment" in export.headers["content-disposition"]
    bibtex = client.get("/api/library/export").text
    assert "@article{P6," in bibtex and r"\&" in bibtex
    assert "An Nguyen and Binh Tran" in bibtex and "10.1234/P6" in bibtex
    with TestClient(create_app(**app_config)) as other:
        assert other.get("/api/library").json() == {"ids": [], "items": []}
        other.cookies.set("rl_profile", client.cookies["rl_profile"])
        assert other.get("/api/library").json()["ids"] == ["P6"]
    assert client.delete("/api/library/P6").json() == {"saved": False}
    assert client.get("/api/library").json()["ids"] == []
    assert client.post("/api/library/unknown").status_code == 404


@pytest.mark.parametrize("method,path,kwargs", [
    ("post", "/api/library/P1", {}),
    ("delete", "/api/library/P1", {}),
    ("post", "/api/recommendations", {"json": {}}),
])
def test_cross_origin_writes_rejected(client, method, path, kwargs):
    response = getattr(client, method)(path, headers={"Origin": "https://attacker.example"}, **kwargs)
    assert response.status_code == 403
    assert client.get("/api/library").json()["ids"] == []


def test_same_origin_write_allowed_and_invalid_cookie_rotated(client):
    client.cookies.clear()
    client.cookies.set("rl_profile", "invalid")
    response = client.post("/api/library/P1", headers={"Origin": "http://testserver"})
    assert response.status_code == 200
    assert "rl_profile=" in response.headers["set-cookie"]
    profile = response.cookies["rl_profile"]
    assert len(profile) == 64 and profile != "invalid"


def test_missing_corpus_fails_with_actionable_message(tmp_path):
    with pytest.raises(RuntimeError, match="scripts/collect.py"):
        with TestClient(create_app(data_dir=tmp_path, db_path=tmp_path / "state.sqlite")):
            pass


def test_jsonl_preserves_unicode_line_separator_inside_fields(app_config, papers):
    papers[0]["abstract"] += " Unicode paragraph separator \u2028 and line break marker \u2029 remain inside JSON."
    (app_config["data_dir"] / "papers.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in papers), encoding="utf8"
    )
    with TestClient(create_app(**app_config)) as client:
        assert "\u2028" in client.get("/api/papers/P1").json()["abstract"]


def test_large_library_seed_set_is_accepted_and_entirely_excluded(app_config, papers):
    corpus = [dict(papers[i % len(papers)], id=f"S{i}", title=f"Paper {i}", references=[]) for i in range(60)]
    (app_config["data_dir"] / "papers.jsonl").write_text("".join(json.dumps(row) + "\n" for row in corpus))
    seeds = [row["id"] for row in corpus[:51]]
    with TestClient(create_app(**app_config)) as client:
        response = client.post("/api/recommendations", json={"seeds": seeds, "limit": 50})
        assert response.status_code == 200
        recommended = {row["id"] for row in response.json()["items"]}
        assert recommended.isdisjoint(seeds)
        assert recommended == {row["id"] for row in corpus[51:]}


def test_replacing_corpus_hides_stale_library_ids_and_exports(app_config, papers):
    with TestClient(create_app(**app_config)) as client:
        client.post("/api/library/P1")
        client.post("/api/library/P2")
        profile = client.cookies["rl_profile"]
    retained = [p for p in papers if p["id"] != "P1"]
    (app_config["data_dir"] / "papers.jsonl").write_text("".join(json.dumps(p) + "\n" for p in retained))
    with TestClient(create_app(**app_config)) as client:
        client.cookies.set("rl_profile", profile)
        library = client.get("/api/library").json()
        assert library["ids"] == ["P2"]
        assert [p["id"] for p in library["items"]] == ["P2"]
        assert [p["id"] for p in client.get("/api/library/export?format=json").json()] == ["P2"]
        assert "@article{P1," not in client.get("/api/library/export").text
        response = client.post("/api/recommendations", json={"seeds": library["ids"]})
        assert response.status_code == 200


def test_experiments_show_every_method_on_the_three_tests(client):
    rows = client.get("/api/experiments").json()["tests"]
    assert [r["method"] for r in rows] == list(METHODS)
    assert all(len(r["ndcg"]) == len(r["hit"]) == 3 for r in rows)


def test_experiments_report_precision_and_map_next_to_ndcg(client):
    rows = client.get("/api/experiments").json()["tests"]
    assert all(len(r[k]) == 3 and all(0 <= v <= 1 for v in r[k]) for r in rows for k in ("precision", "map"))


def test_search_filters_by_entity(client):
    assert client.get("/api/search", params={"venue": "SIGIR"}).json()["total"] == 2
    assert client.get("/api/search", params={"author": "An Nguyen"}).json()["total"] == 6
    assert client.get("/api/search", params={"author": "Nobody"}).json()["total"] == 0


def test_dashboard_statistics_name_communities_and_hits_leaders(client):
    stats = client.get("/api/stats").json()
    assert stats["community_summaries"][0]["size"] >= stats["community_summaries"][-1]["size"]
    assert all(c["terms"] and c["central"]["id"] for c in stats["community_summaries"])
    assert stats["authorities"][0]["id"] == "P3"  # cited by every paper that cites anything
    assert stats["top_venues"][0][1] == 2


def test_arxiv_record_fills_a_missing_abstract_for_display_only(app_config, papers):
    papers[4]["abstract"] = ""
    data = app_config["data_dir"]
    (data / "papers.jsonl").write_text("".join(json.dumps(p) + "\n" for p in papers))
    record = dict(id="P5", arxiv_id="2101.00001", title="Opinion mining in reviews", abstract="We fine-tune BERT.",
                  authors=["An Nguyen"], primary_category="cs.CL", categories=["cs.CL"], published="2021-01-01",
                  abs_url="https://arxiv.org/abs/2101.00001", pdf_url="https://arxiv.org/pdf/2101.00001")
    (data / "arxiv.jsonl").write_text(json.dumps(record) + "\n")
    with TestClient(create_app(**app_config)) as client:
        detail = client.get("/api/papers/P5").json()
        assert detail["abstract"] == "" and detail["arxiv"]["arxiv_id"] == "2101.00001"
        item = client.get("/api/search", params={"q": "opinion"}).json()["items"][0]
        assert item["abstract_source"] == "arXiv" and item["abstract"] == "We fine-tune BERT."
        assert client.app.state.engine.texts[4] == "Opinion mining in reviews "  # the rankers keep the snapshot


def test_search_flags_broad_matches_without_discarding_them(client):
    result = client.get("/api/search", params={"q": "graph cross modal distill"}).json()
    assert result["total"] > 0
    assert result["has_close_matches"] is False


def test_a_suggestion_with_the_title_of_a_saved_paper_says_so(app_config, papers):
    papers[2]["title"] = "Graph Neural Networks."  # P3, cited by the saved paper, now shares the title of P1
    (app_config["data_dir"] / "papers.jsonl").write_text("".join(json.dumps(p) + "\n" for p in papers))
    with TestClient(create_app(**app_config)) as client:
        result = client.post("/api/recommendations", json={"seeds": ["P1"], "method": "popular", "limit": 10}).json()
        notes = {p["id"]: p["same_title_as_saved"] for p in result["items"]}
        assert notes["P3"] and not notes["P2"]


def test_a_suggestion_limits_cociting_evidence_to_three_newest_papers(app_config, papers):
    for p in papers:
        if p["id"] in ("P4", "P5", "P6"):
            p["references"] = ["P3", "P1"]
    (app_config["data_dir"] / "papers.jsonl").write_text("".join(json.dumps(p) + "\n" for p in papers))
    with TestClient(create_app(**app_config)) as client:
        result = client.post("/api/recommendations", json={"seeds": ["P1"], "method": "cocitation", "limit": 10}).json()
    item = next(p for p in result["items"] if p["id"] == "P3")
    assert item["cociting_count"] == 4
    assert [c["paper_id"] for c in item["cociting"]] == ["P6", "P5", "P4"]


def test_library_graph_links_saved_papers_and_suggestions(client):
    graph = client.post("/api/library-graph", json={"seeds": ["P3", "P1"], "suggestions": ["P2", "P5"]}).json()
    assert [(n["id"], n["role"], n["rank"]) for n in graph["nodes"]] == [
        ("P3", "saved", None), ("P1", "saved", None), ("P2", "suggestion", 1), ("P5", "suggestion", 2)]
    # P2 cites both saved papers; nothing cites P2 together with them, and P5 has no link at all.
    assert graph["links"] == [dict(saved="P3", suggestion="P2", cociting=0, direct="cites_saved"),
                              dict(saved="P1", suggestion="P2", cociting=0, direct="cites_saved")]
    cocited = client.post("/api/library-graph", json={"seeds": ["P3"], "suggestions": ["P1"]}).json()
    assert cocited["links"] == [dict(saved="P3", suggestion="P1", cociting=1, direct="cites_saved")]  # P2 cites both


@pytest.mark.parametrize("body", [{"seeds": ["missing"]}, {"suggestions": ["missing"]}, {"suggestions": ["P1"] * 51}])
def test_library_graph_validation(client, body):
    assert client.post("/api/library-graph", json=body).status_code == 422


def test_library_citation_graph_draws_the_saved_papers_and_their_neighbors(client):
    assert client.get("/api/graph", params={"library": True}).json()["seeds"] == []
    client.post("/api/library/P3")
    graph = client.get("/api/graph", params={"library": True, "limit": 3}).json()
    ids = [n["id"] for n in graph["nodes"]]
    assert graph["seeds"] == ["P3"] and ids[0] == "P3" and len(ids) == 3
    neighbors = {e["source"] for e in graph["edges"] if e["target"] == "P3"} | {
        e["target"] for e in graph["edges"] if e["source"] == "P3"}
    assert set(ids[1:]) <= neighbors
    assert all({"pagerank", "community", "x", "y"} <= set(n) for n in graph["nodes"])
