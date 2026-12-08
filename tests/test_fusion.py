"""Rank fusion ranks a candidate by its hybrid rank and its cocitation rank together."""
import json

import pytest
from fastapi.testclient import TestClient

from researchlens.api import create_app
from researchlens.mining import MiningEngine

# S has no references, so personalized PageRank keeps all mass on S and the hybrid rank is the content rank:
# C1 (same title as S), B (3 shared terms), N (1 shared term), then K, W1, W2, W3 tied at zero in corpus order.
# W1 and W2 cite S with K, W3 cites S with B: cocitation ranks K first, B second.
TITLES = {
    "S": ("alpha beta gamma delta", []),
    "C1": ("alpha beta gamma delta", []),
    "B": ("alpha beta gamma omega", []),
    "N": ("alpha sigma tau", []),
    "K": ("zeta eta theta", []),
    "W1": ("kappa lambda", ["S", "K"]),
    "W2": ("rho phi", ["S", "K"]),
    "W3": ("chi psi mu", ["S", "B"]),
}
BEST = 1 / 62 + 1 / 62


@pytest.fixture
def fusion_papers(papers):
    return [dict(papers[0], id=pid, title=title, abstract="", references=refs)
            for pid, (title, refs) in TITLES.items()]


@pytest.fixture
def fusion_engine(fusion_papers):
    return MiningEngine(fusion_papers)


def ids(result):
    return [p["id"] for p in result["items"]]


def by_id(result):
    return {p["id"]: p for p in result["items"]}


def test_a_candidate_ranked_well_by_both_lists_beats_the_leader_of_one(fusion_engine):
    result = fusion_engine.recommend(["S"], method="fusion", limit=3)
    assert ids(result) == ["B", "K", "C1"]
    assert ids(fusion_engine.recommend(["S"], method="hybrid"))[:3] == ["C1", "B", "N"]
    scores = [p["score"] for p in result["items"]]
    assert scores == pytest.approx([1.0, (1 / 61 + 1 / 64) / BEST, (1 / 61) / BEST])


def test_fusion_never_returns_saved_papers(fusion_engine):
    result = fusion_engine.recommend(["S", "K", "S"], method="fusion", limit=50)
    assert set(ids(result)) == {"C1", "B", "N", "W1", "W2", "W3"}
    assert fusion_engine.recommend(fusion_engine.ids, method="fusion")["items"] == []


def test_each_item_names_its_two_ranks_and_the_papers_citing_it(fusion_engine):
    items = by_id(fusion_engine.recommend(["S"], method="fusion"))
    seed = {"seed_id": "S", "seed_title": "alpha beta gamma delta"}
    assert items["K"]["cociting_count"] == 2
    assert items["K"]["cociting"] == [dict(seed, paper_id="W1", paper_title="kappa lambda"),
                                      dict(seed, paper_id="W2", paper_title="rho phi")]
    assert items["K"]["reason"] == "Hybrid rank 4 and cocitation rank 1, merged by reciprocal rank fusion."
    assert items["B"]["reason"].startswith("Hybrid rank 2 and cocitation rank 2, merged by reciprocal rank fusion. "
                                           "Shared terms: ")
    assert set(items["B"]["shared_terms"]) == {"alpha", "beta", "gamma"}
    assert items["W1"]["cociting"] == [] and items["W1"]["reason"] == ("Hybrid rank 5 and no cocitation, merged by "
                                                                       "reciprocal rank fusion.")


def test_fusion_fills_the_list_with_papers_nobody_cites_together_with_a_saved_paper(fusion_engine):
    assert ids(fusion_engine.recommend(["S"], method="cocitation", limit=5)) == ["K", "B"]
    assert ids(fusion_engine.recommend(["S"], method="fusion", limit=5)) == ["B", "K", "C1", "N", "W1"]


def test_diversity_reranks_the_list(fusion_engine):
    diverse = fusion_engine.recommend(["S"], method="fusion", diversity=1)
    assert ids(diverse) == ["B", "K", "W1", "W2", "W3", "N", "C1"]
    assert all(p["reason"].endswith(" Reranked for diversity with weight 1.") for p in diverse["items"])


@pytest.mark.parametrize("method", ["rrf", "Fusion", ""])
def test_an_unknown_method_is_rejected(fusion_engine, method):
    with pytest.raises(ValueError):
        fusion_engine.recommend(["S"], method=method)


def test_the_api_ranks_with_the_walk_when_the_model_is_missing(app_config, fusion_papers):
    (app_config["data_dir"] / "papers.jsonl").write_text("".join(json.dumps(p) + "\n" for p in fusion_papers))
    (app_config["data_dir"] / "reviews.jsonl").unlink()
    with TestClient(create_app(**app_config)) as client:
        client.app.state.ltr = None
        result = client.post("/api/recommendations", json={"seeds": ["S"]}).json()
        # W1 and W2 lead the walk from S to K, W3 to B: K gets twice the weight of B.
        assert result["method"] == "walk" and ids(result) == ["K", "B"]
        assert [c["paper_id"] for c in by_id(result)["B"]["cociting"]] == ["W3"]
        fusion = client.post("/api/recommendations", json={"seeds": ["S"], "method": "fusion"}).json()
        # C1 has the title and year of the saved paper S, so the app takes it for S and leaves it out.
        assert ids(fusion) == ["B", "K", "N", "W1", "W2", "W3"]
        assert client.post("/api/recommendations", json={"seeds": ["S"], "method": "rrf"}).status_code == 422
