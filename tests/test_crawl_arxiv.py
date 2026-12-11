"""The arXiv crawler's parsing and matching, offline, on a saved Atom feed."""
import httpx

from researchlens import arxiv
from scripts.crawl_arxiv import entries, known_arxiv_id, match

FEED = """<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom" xmlns:arxiv="http://arxiv.org/schemas/atom">
  <entry>
    <id>http://arxiv.org/abs/1810.00826v4</id>
    <published>2018-10-01T17:59:21Z</published>
    <title>How Powerful are Graph
      Neural Networks?</title>
    <summary>  Graph Neural Networks (GNNs) are an effective framework.  </summary>
    <author><name>Keyulu Xu</name></author>
    <author><name>Stefanie Jegelka</name></author>
    <arxiv:primary_category term="cs.LG"/>
    <category term="cs.LG"/>
    <category term="stat.ML"/>
  </entry>
  <entry>
    <id>http://arxiv.org/abs/2001.00001v1</id>
    <published>2020-01-01T00:00:00Z</published>
    <title>How Powerful are Graph Neural Networks</title>
    <summary>Another paper with the same words.</summary>
    <author><name>Someone Else</name></author>
    <arxiv:primary_category term="cs.AI"/>
    <category term="cs.AI"/>
  </entry>
</feed>"""


def test_entries_parse_id_title_abstract_authors_and_categories():
    first = next(entries(FEED))
    assert first["arxiv_id"] == "1810.00826"
    assert first["title"] == "How Powerful are Graph Neural Networks?"
    assert first["abstract"] == "Graph Neural Networks (GNNs) are an effective framework."
    assert first["authors"] == ["Keyulu Xu", "Stefanie Jegelka"]
    assert first["primary_category"] == "cs.LG" and first["categories"] == ["cs.LG", "stat.ML"]
    assert first["published"] == "2018-10-01" and first["pdf_url"] == "https://arxiv.org/pdf/1810.00826"


def test_match_needs_the_same_title_and_an_author_in_common():
    results = list(entries(FEED))
    paper = {"title": "How powerful are graph neural networks", "authors": ["K. Xu", "W. Hu"]}
    assert match(paper, results)["arxiv_id"] == "1810.00826"
    assert match(dict(paper, authors=["Nobody Here"]), results) is None
    assert match(dict(paper, authors=["Le Xu"]), results) is None  # a common surname alone is not enough
    assert match(dict(paper, title="How powerful are graph neural networks in practice"), results) is None


def test_known_arxiv_id_reads_dois_and_urls():
    assert known_arxiv_id({"doi": "https://doi.org/10.48550/arxiv.1706.03762"}) == "1706.03762"
    assert known_arxiv_id({"url": "https://arxiv.org/abs/1609.02907"}) == "1609.02907"
    assert known_arxiv_id({"doi": "https://doi.org/10.1109/cvpr.2016.90", "url": None}) is None


def test_live_arxiv_results_can_be_saved_in_the_workspace(client, monkeypatch):
    feed = FEED.replace("  <entry>", '  <totalResults xmlns="http://a9.com/-/spec/opensearch/1.1/">2</totalResults>\n  <entry>', 1)
    sent = []

    def fetch(url, *, params, **kwargs):
        sent.append(params)
        return httpx.Response(200, content=feed, request=httpx.Request("GET", url))

    monkeypatch.setattr(arxiv.httpx, "get", fetch)
    monkeypatch.setattr(arxiv, "INTERVAL", 0)
    monkeypatch.setattr(client.app.state.online, "search", lambda *args, **kwargs: {"items": []})
    response = client.get("/api/arxiv/search", params={"q": "graph neur", "year_min": 2018})
    assert response.status_code == 200
    assert response.json()["total"] == 2
    assert "ti:neur*" in sent[0]["search_query"] and "201801010000" in sent[0]["search_query"]
    first = response.json()["items"][0]
    assert first["abstract"] and first["workspace_id"] is None
    pid = first["id"]
    result = client.post("/api/discovery/import", json={"id": pid, "source": "arxiv"})
    assert result.status_code == 200 and result.json()["added"]
    assert sent[1] == {"id_list": "1810.00826"}
    assert client.post(f"/api/library/{pid}").status_code == 200
    assert client.get("/api/library").json()["ids"] == [pid]
    assert client.get(f"/api/papers/{pid}").json()["abstract"] == first["abstract"]


def test_arxiv_import_enriches_citations_from_openalex_when_matched(client, monkeypatch):
    feed = FEED.replace("  <entry>", '  <totalResults xmlns="http://a9.com/-/spec/opensearch/1.1/">2</totalResults>\n  <entry>', 1)
    monkeypatch.setattr(arxiv.httpx, "get", lambda url, **kwargs: httpx.Response(200, content=feed, request=httpx.Request("GET", url)))
    monkeypatch.setattr(arxiv, "INTERVAL", 0)
    matched = {
        "id": "W999999", "title": "How Powerful are Graph Neural Networks?", "abstract": "", "year": 2018,
        "authors": ["Keyulu Xu", "Stefanie Jegelka"], "venue": "ICLR", "doi": "https://doi.org/10.1234/iclr.2019.gin",
        "url": "https://doi.org/10.1234/iclr.2019.gin", "pdf_url": None, "open_access": True, "topics": ["GNN"],
        "collection_topic": "ICLR", "citations": 500, "references": ["P1", "P3"], "source": "OpenAlex",
        "conference": "ICLR", "metadata_url": "https://api.openalex.org/works/W999999",
    }
    monkeypatch.setattr(client.app.state.online, "search", lambda *args, **kwargs: {"items": [matched]})
    result = client.post("/api/discovery/import", json={"id": "arxiv-1810.00826", "source": "arxiv"})
    assert result.status_code == 200 and result.json()["id"] == "W999999" and result.json()["warning"] is None
    assert client.app.state.engine.graph.has_edge("W999999", "P1")
    assert client.app.state.engine.by_id["W999999"]["abstract"].startswith("Graph Neural Networks")
