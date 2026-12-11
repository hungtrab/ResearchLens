"""Learning to rank, as the app and the API use it."""
import pickle
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.exceptions import InconsistentVersionWarning

from researchlens.api import create_app
from researchlens.ltr import SIGNALS, LTRModel, with_ranks

MODEL = Path(__file__).resolve().parents[1] / "artifacts/ltr_model.pkl"
needs_model = pytest.mark.skipif(not MODEL.exists(), reason="the trained model is missing")


@pytest.fixture
def ltr():
    return LTRModel.load(MODEL)


def test_the_method_needs_a_model(engine):
    with pytest.raises(ValueError, match="learning to rank model is not available"):
        engine.recommend(["P1"], method="ltr")


@needs_model
def test_papers_come_in_order_of_probability_with_their_signals(engine, ltr):
    items = engine.recommend(["P1"], limit=5, method="ltr", ltr=ltr)["items"]
    assert items and "P1" not in [p["id"] for p in items]
    scores = [p["score"] for p in items]
    assert scores == sorted(scores, reverse=True) and all(0 <= s <= 1 for s in scores)
    assert all(p["reason"].startswith(f"Learning to rank score {p['score']:.2f}. Signals: ") for p in items)


@needs_model
def test_the_first_paper_is_the_most_likely_one(engine, ltr):
    ids, probability, _ = ltr.rank(engine, ["P1"])
    top = engine.recommend(["P1"], limit=1, method="ltr", ltr=ltr)["items"][0]
    assert top["id"] == ids[int(np.argmax(probability))]
    assert top["score"] == pytest.approx(float(probability.max()))


def test_a_model_trained_on_other_signals_is_refused(tmp_path):
    path = tmp_path / "model.pkl"
    path.write_bytes(pickle.dumps(dict(model=None, signals=SIGNALS + ("unknown",))))
    with pytest.raises(ValueError, match="other signals"):
        LTRModel.load(path)


def test_rank_columns_do_not_depend_on_scale():
    x = np.array([[1.0, 10.0], [2.0, 30.0], [3.0, 20.0]])
    ranked = with_ranks(x)
    assert ranked.shape == (3, 4)
    assert np.array_equal(ranked[:, 2:], with_ranks(x * 1000)[:, 2:])
    assert ranked[:, 2:].max() == 1


@needs_model
def test_the_api_ranks_with_the_model_by_default(client):
    result = client.post("/api/recommendations", json=dict(seeds=["P1"], limit=3)).json()
    assert result["method"] == "ltr" and result["items"][0]["reason"].startswith("Learning to rank score ")


def test_without_the_model_the_api_ranks_with_the_walk(client):
    client.app.state.ltr = None
    assert client.post("/api/recommendations", json=dict(seeds=["P1"], limit=3)).json()["method"] == "walk"
    response = client.post("/api/recommendations", json=dict(seeds=["P1"], method="ltr"))
    assert response.status_code == 422 and "learning to rank model" in response.json()["detail"]


@needs_model
def test_incompatible_model_is_disabled_at_startup(app_config, monkeypatch):
    def incompatible(path):
        raise InconsistentVersionWarning(estimator_name="LogisticRegression", current_sklearn_version="1.7.2",
                                         original_sklearn_version="1.9.1")

    monkeypatch.setattr(LTRModel, "load_for_serving", incompatible)
    with TestClient(create_app(**app_config)) as client:
        assert client.get("/api/health").json()["ltr_model"] is False
        response = client.post("/api/recommendations", json={"seeds": ["P1"]})
        assert response.status_code == 200 and response.json()["method"] == "walk"


def test_automatic_ranking_uses_content_for_isolated_papers(client):
    response = client.post("/api/recommendations", json={"seeds": ["P5"]})
    result = response.json()
    assert response.status_code == 200 and result["method"] == "content"
    assert "no citation links" in result["notice"] and result["items"]



@needs_model
def test_without_cocitation_automatic_keeps_learning_to_rank_and_says_why(client):
    """P4 cites P3 but no paper cites P4: the walk reaches nothing, while learning to rank still reads the direct link."""
    assert client.post("/api/recommendations", json={"seeds": ["P4"], "method": "walk"}).json()["items"] == []
    result = client.post("/api/recommendations", json={"seeds": ["P4"]}).json()
    assert result["method"] == "ltr" and result["items"] and "no cocitation evidence" in result["notice"]


def test_without_cocitation_or_model_automatic_ranks_by_content_instead_of_an_empty_walk(client):
    client.app.state.ltr = None
    result = client.post("/api/recommendations", json={"seeds": ["P4"]}).json()
    assert result["method"] == "content" and result["items"] and "no cocitation evidence" in result["notice"]


def test_a_reason_without_graph_evidence_names_what_the_score_rests_on():
    from researchlens.mining import ltr_reason
    row = dict(cocitation=0, walk=0, content=0.48, personalized_pagerank=0.1, cited_by_saved=0, cites_saved=0,
               shared_references=np.log1p(2), citation_count=np.log1p(40), age=2)
    reason = ltr_reason(0.9, [row[s] for s in SIGNALS])
    assert "shares references with the saved papers 2 times" in reason
    assert "title and abstract similarity 0.48 of the best" in reason and reason.endswith("2 years old.")
    linked = dict(row, cited_by_saved=1)
    assert "similarity" not in ltr_reason(0.9, [linked[s] for s in SIGNALS])


def test_citation_links_cache_does_not_leak_replaced_engines(papers):
    import gc
    import weakref
    from researchlens.ltr import citation_links
    from researchlens.mining import MiningEngine

    temp = MiningEngine(papers)
    ref = weakref.ref(temp)
    citation_links(temp)
    del temp
    gc.collect()
    assert ref() is None
