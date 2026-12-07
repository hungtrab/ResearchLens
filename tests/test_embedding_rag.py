import numpy as np
import pytest
from fastapi.testclient import TestClient

from researchlens import embedding, rag
from researchlens.api import create_app
from researchlens.mining import MiningEngine
from researchlens.rag import check, parse, retrieve


def ids(result):
    return [p["id"] for p in result["items"]]


def test_search_by_embedding_finds_a_paper_that_shares_no_word_with_the_query(vector_engine):
    assert vector_engine.search("feelings in critiques", "bm25")["total"] == 0
    assert ids(vector_engine.search("feelings in critiques", "embedding"))[0] == "P5"


def test_merged_search_keeps_the_matches_by_words_and_by_meaning(vector_engine):
    found = ids(vector_engine.search("document feelings", "bm25_embedding"))
    assert {"P3", "P4", "P5"} <= set(found)
    assert "P5" not in ids(vector_engine.search("document feelings", "bm25"))


def test_search_by_embedding_applies_the_filters(vector_engine):
    assert set(ids(vector_engine.search("feelings", "embedding", year_min=2021))) == {"P5", "P6"}
    assert ids(vector_engine.search('feelings -sentiment', "embedding", year_min=2021)) == ["P6"]


def test_search_by_embedding_needs_one_vector_per_paper(papers, engine):
    with pytest.raises(ValueError, match="unavailable"):
        engine.search("graph", "embedding")
    with pytest.raises(ValueError, match="one vector per paper"):
        MiningEngine(papers, np.zeros((2, embedding.DIMENSIONS)))


def test_saved_vectors_are_reused_until_the_text_of_a_paper_changes(papers, tmp_path):
    path = tmp_path / "vectors.npz"
    vectors, embedded = embedding.document_vectors(papers, path)
    assert embedded == len(papers)
    embedding.save_vectors(path, papers, vectors)
    changed = [dict(p, abstract="A new abstract.") if p["id"] == "P2" else p for p in papers]
    again, embedded = embedding.document_vectors(changed, path)
    assert embedded == 1
    assert np.allclose(again[0], vectors[0], atol=1e-3) and not np.allclose(again[1], vectors[1], atol=1e-3)


def test_the_app_searches_by_words_and_meaning_unless_the_model_is_missing(app_config, monkeypatch):
    with TestClient(create_app(**app_config)) as client:
        assert client.get("/api/health").json()["embedding"] is True
        result = client.get("/api/search", params={"q": "feelings in critiques"}).json()
        assert result["method"] == "bm25_embedding" and result["items"][0]["id"] == "P5"

    def offline(texts, batch=32):
        raise OSError("no network")

    monkeypatch.setattr(embedding, "embed", offline)
    with TestClient(create_app(**app_config)) as client:
        assert client.get("/api/health").json()["embedding"] is False
        assert client.get("/api/search", params={"q": "sentiment"}).json()["method"] == "hybrid"
        assert client.get("/api/search", params={"q": "sentiment", "method": "embedding"}).status_code == 422


def test_a_question_is_searched_without_the_query_syntax(vector_engine):
    assert retrieve(vector_engine, '"Why" -graph search AND retrieval?', "bm25", seeds=0)[:2] == ["P4", "P3"]
    with pytest.raises(ValueError):
        vector_engine.search('unclosed "quote', "bm25")
    assert retrieve(vector_engine, 'unclosed "quote search', "bm25", seeds=0) == ["P3", "P4"]


def test_the_citation_graph_adds_papers_that_the_best_hits_cite(vector_engine):
    alone = retrieve(vector_engine, "citation graph ranking", "bm25", seeds=0)
    expanded = retrieve(vector_engine, "citation graph ranking", "bm25", seeds=1, expander="graph")
    assert alone[0] == "P4" and "P3" not in alone
    assert expanded[0] == "P4" and "P3" in expanded


def test_co_citation_adds_papers_cited_together_with_the_best_hits(vector_engine):
    # P2 cites P1 and P3, so P3 is co-cited with P1 although it shares no word with the question.
    assert "P3" not in retrieve(vector_engine, "node representations", "bm25", seeds=0)
    assert "P3" in retrieve(vector_engine, "node representations", "bm25", seeds=1, expander="cocitation")


def test_only_quotes_copied_from_the_cited_paper_count_as_evidence(papers):
    answer = parse('Here you go: {"sentences": [{"text": "GNNs learn nodes.", "quotes": {'
                   '"1": "learn node representations with GCN", "2": "BM25 and BERT support", "3": "on Cora", '
                   '"9": "Graph neural networks"}}], "read_first": [1]} Hope it helps.')
    quotes = check(answer, papers[:3])[0]["quotes"]
    assert [q["found"] for q in quotes] == [True, False, False, False]
    assert [q["valid_number"] for q in quotes] == [True, True, True, False]
    assert parse("no json here") is None and check(None, papers) == []


def test_an_empty_library_with_a_question_gets_papers_with_their_evidence(client):
    r = client.post("/api/recommendations", json={"seeds": [], "topic": "node representations"}).json()
    assert r["cold_start"] and r["question"]
    assert r["items"][0]["id"] == "P1" and r["items"][0]["reason"].startswith("Search rank 1 for your question")
    pagerank_only = client.post("/api/recommendations", json={"seeds": []}).json()
    assert pagerank_only["cold_start"] and "question" not in pagerank_only


def test_a_paper_found_through_cocitation_shows_the_paper_that_cites_it_with_a_search_result(engine):
    # Without vectors the question is searched by words: P1 and P2 match, and P2 cites P3 together with P1.
    by_id = {x["id"]: x for x in rag.starting_points(engine, "node representations")}
    assert by_id["P3"]["reason"].startswith("1 paper cites it together with one of the five best search results")
    assert by_id["P3"]["witnesses"][0]["paper_id"] == "P2" and by_id["P3"]["witnesses"][0]["seed_id"] == "P1"


def test_a_written_answer_needs_a_configured_model_and_keeps_only_checked_quotes(client, monkeypatch):
    assert client.post("/api/answer", json={"question": "node representations"}).status_code == 503
    for name, value in (("LLM_BASE_URL", "http://model.invalid"), ("LLM_API_KEY", "k"), ("LLM_MODEL", "m")):
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(rag, "complete", lambda prompt: '{"sentences": [{"text": "Start here.", "quotes": '
                        '{"1": "learn node representations with GCN", "2": "a phrase nobody wrote"}}], '
                        '"read_first": [1, 1, 12]}')
    r = client.post("/api/answer", json={"question": "node representations"}).json()
    assert [q["found"] for q in r["sentences"][0]["quotes"]] == [True, False]
    assert r["read_first"] == [r["papers"][0]["id"]] and len(r["papers"]) <= 10
    # A model can break the format; the app then shows what it can use instead of failing.
    monkeypatch.setattr(rag, "complete", lambda prompt: '{"sentences": ["Start here.", {"text": "Then this.", '
                        '"quotes": ["learn node representations with GCN"]}], "read_first": "1, 2"}')
    r = client.post("/api/answer", json={"question": "node representations"})
    assert r.status_code == 200 and r.json()["sentences"] == [{"text": "Then this.", "quotes": []}]
    assert r.json()["read_first"] == []
