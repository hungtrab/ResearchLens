import numpy as np
import pytest
from fastapi.testclient import TestClient

from researchlens import embedding
from researchlens.api import create_app
from researchlens.mining import MiningEngine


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
        assert client.get("/api/search", params={"q": "sentiment"}).json()["method"] == "bm25"
        assert client.get("/api/search", params={"q": "sentiment", "method": "embedding"}).status_code == 422


def test_a_word_no_paper_holds_is_not_shown_as_close_matches(app_config):
    """The merged search still lists the papers closest in meaning, but flags that none holds the query's words, so
    the app offers arXiv instead of passing them off as matches."""
    with TestClient(create_app(**app_config)) as client:
        nonsense = client.get("/api/search", params={"q": "zzzxqpaperunfindable", "year_min": 2017}).json()
        assert nonsense["method"] == "bm25_embedding" and nonsense["has_close_matches"] is False
        assert client.get("/api/search", params={"q": "graph"}).json()["has_close_matches"] is True
