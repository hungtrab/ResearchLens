"""Learning to rank, as the app and the API use it."""
import pickle
from pathlib import Path

import numpy as np
import pytest

from researchlens.ltr import SIGNALS, LTRModel, with_ranks

MODEL = Path(__file__).resolve().parents[1] / "artifacts/ltr_model.pkl"
needs_model = pytest.mark.skipif(not MODEL.exists(), reason="the trained model is missing")


@pytest.fixture
def ltr():
    return LTRModel.load(MODEL)


def test_the_method_needs_a_model(vector_engine):
    with pytest.raises(ValueError, match="learning to rank model is not available"):
        vector_engine.recommend(["P1"], method="ltr")


@needs_model
def test_the_model_needs_the_embedding_vectors(engine, ltr):
    with pytest.raises(ValueError, match="embedding vectors"):
        ltr.rank(engine, ["P1"])


@needs_model
def test_papers_come_in_order_of_probability_with_their_signals(vector_engine, ltr):
    items = vector_engine.recommend(["P1"], limit=5, method="ltr", ltr=ltr)["items"]
    assert items and "P1" not in [p["id"] for p in items]
    scores = [p["score"] for p in items]
    assert scores == sorted(scores, reverse=True) and all(0 <= s <= 1 for s in scores)
    assert all(p["reason"].startswith(f"Learning to rank score {p['score']:.2f}. Signals: ") for p in items)


@needs_model
def test_the_first_paper_is_the_most_likely_one(vector_engine, ltr):
    ids, probability, _ = ltr.rank(vector_engine, ["P1"])
    top = vector_engine.recommend(["P1"], limit=1, method="ltr", ltr=ltr)["items"][0]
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
