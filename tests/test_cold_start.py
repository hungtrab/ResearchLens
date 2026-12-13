import json

import pytest
from fastapi.testclient import TestClient

from researchlens.api import create_app
from researchlens.evaluation import uniform_random_metrics
from researchlens.ltr import candidates
from researchlens.mining import MiningEngine
from scripts.evaluate_cold_start import grouped_metrics, reference_tasks


def test_normalized_coupling_retrieves_a_zero_citation_paper_outside_the_hybrid_pool(papers):
    template = papers[0]
    seed = dict(template, id="seed", references=["external", "seed-only", "external"])
    noise = [dict(template, id=f"noise{i}", references=[]) for i in range(310)]
    target = dict(template, id="target", title="Unrelated vocabulary", abstract="",
                  references=["external"], citations=0)
    engine = MiningEngine([seed, *noise, target])

    baseline, _ = candidates(engine, ["seed"])
    ids, rows = candidates(engine, ["seed"], coupling=True)
    assert "target" not in baseline
    assert rows[ids.index("target"), -1] == pytest.approx(2 ** -0.5)
    item, = engine.recommend(["seed"], method="coupling")["items"]
    assert item["id"] == "target" and item["local_citations"] == 0
    assert item["bibliographic_coupling"]["shared_references"] == [{"id": "external", "title": None}]


def test_catalog_papers_join_recommendations_with_canonical_citation_links(app_config, papers):
    conference = app_config["data_dir"] / "conferences"
    conference.mkdir()
    alias = dict(papers[2], id="catalog-alias", conference="ICML")
    earlier = dict(papers[4], id="early", title="A saved conference study", conference="ICML", doi=None,
                   references=["catalog-alias"])
    candidate = dict(papers[5], id="catalog-target", title="A different conference study", conference="ICML", doi=None, citations=0,
                     references=["catalog-alias"])
    (conference / "papers.jsonl").write_text(
        "".join(json.dumps(p) + "\n" for p in (alias, earlier, candidate)), encoding="utf-8")
    with TestClient(create_app(**app_config)) as client:
        engine = client.app.state.engine
        assert len(engine.ids) == len(papers) + 2
        assert engine.graph.has_edge("catalog-target", "P3")
        assert engine.graph.in_degree("catalog-target") == 0
        assert client.get("/api/catalog/papers/catalog-alias").json()["workspace_id"] == "P3"
        response = client.post("/api/recommendations", json={"seeds": ["early"], "method": "coupling"})
        assert "catalog-target" in [item["id"] for item in response.json()["items"]]
        client.app.state.ltr = None
        automatic = client.post("/api/recommendations", json={"seeds": ["early"]}).json()
        assert automatic["method"] == "coupling"
        assert "catalog-target" in [item["id"] for item in automatic["items"]]
        assert client.post("/api/library/catalog-target").status_code == 200


def test_temporal_cohorts_use_incoming_edges_and_keep_the_same_ranking(papers):
    template = papers[0]
    corpus = [dict(template, id=f"p{i}", year=2020, citations=999, references=["p2"] if i > 1 else [])
              for i in range(9)]
    corpus[-1]["references"].append("p1")
    future = dict(template, id="future", year=2021, references=[p["id"] for p in corpus])
    engine = MiningEngine(corpus)
    [(source, seeds, targets)] = reference_tasks(engine, {}, [future], 2020, 2021, 1)
    assert source == "future" and len(seeds) == 6 and len(targets) == 3
    assert engine.graph.in_degree("p0") == 0 and engine.graph.in_degree("p1") == 1
    scores = grouped_metrics(engine, {"ltr": (["p1", "p2"], ["p1", "p2", "p0"])}, {"p0", "p1", "p2"})
    assert scores["0"]["ltr"]["recall"] == 0
    assert scores["0"]["ltr"]["candidate_recall"] == 1
    assert scores["1–5"]["ltr"]["ndcg"] == 1
    assert scores[">5"]["ltr"]["ndcg"] == pytest.approx(1 / 1.584962500721156)


def test_fixed_pool_reranking_does_not_add_graph_or_coupling_candidates(engine):
    pool = ["P5", "P4"]
    for coupling in (False, True):
        ids, rows = candidates(engine, ["P1"], coupling=coupling, pool_ids=pool)
        assert ids == pool and len(rows) == 2


def test_uniform_random_uses_full_hidden_labels_even_when_one_is_outside_the_pool():
    result = uniform_random_metrics(candidate_count=3, target_count=2, eligible_targets=1, k=2)
    assert result == pytest.approx(dict(ndcg=1 / 3, recall=1 / 3, hit=2 / 3))
