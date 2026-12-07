"""The arXiv crawler's parsing and matching, offline, on a saved Atom feed."""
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
