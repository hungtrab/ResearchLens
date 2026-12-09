"""The harvester merges the records of one paper and drops records without authors, and the catalog crawler
removes LaTeX from titles."""
from scripts.collect import drop_authorless, merge_duplicates, person, same_paper
from scripts.crawl_conferences import plain_title


def record(pid, title, authors, year, citations=0, references=(), abstract=""):
    return dict(id=pid, title=title, authors=list(authors), year=year, citations=citations,
                references=list(references), abstract=abstract)


def test_a_person_is_the_first_initial_and_surname_in_either_order():
    assert person("Thomas N. Kipf") == person("Kipf, T.") == "t kipf"
    assert person("Łukasz Kaiser") == person("Lukasz Kaiser") == "l kaiser"
    assert person("") == ""


def test_records_of_one_paper_are_merged_with_all_their_links():
    papers = [record("W1", "Graph Networks", ["Ann Lee"], 2021, 5, ["W9"]),
              record("W2", "Graph networks.", ["A. Lee"], 2019, 9, ["W8", "W1"], "An abstract"),
              record("W3", "Graph Networks", ["Bo Lee"], 2020),  # another first author: another paper
              record("W4", "Survey", ["Cy Ng"], 2022, 0, ["W1", "W2"])]
    merged, kept = merge_duplicates(papers)
    by_id = {p["id"]: p for p in merged}
    assert set(by_id) == {"W2", "W3", "W4"} and kept["W1"] == "W2"  # the most cited record keeps its id
    assert by_id["W2"]["year"] == 2019 and by_id["W2"]["abstract"] == "An abstract"
    assert by_id["W2"]["references"] == ["W9", "W8"] and by_id["W2"]["alternate_ids"] == ["W1"]
    assert by_id["W4"]["references"] == ["W2"]  # a link to either record now points at the kept one, once


def test_records_without_authors_are_never_merged():
    assert not same_paper(record("A", "Deep Learning", [], 2015), record("B", "Deep Learning", [], 2016))


def test_records_without_authors_leave_with_the_links_to_them():
    papers = [record("V", "Advances in Information Retrieval", [], 2019, 3, ["P"]),
              record("P", "A Paper", ["Ann Lee"], 2018, 1, ["Q", "OUT"]),
              record("Q", "Another Paper", ["Bo Ng"], 2020, 0, ["V", "P"])]
    kept = {p["id"]: p for p in drop_authorless(papers)}
    assert set(kept) == {"P", "Q"}
    assert kept["Q"]["references"] == ["P"] and kept["P"]["references"] == ["Q", "OUT"]


def test_catalog_titles_lose_their_latex():
    assert plain_title("\\textit{GeoHard}: Towards") == "GeoHard: Towards"
    assert plain_title("Refer360^{\\circ}: A Dataset") == "Refer360°: A Dataset"
    assert plain_title("Kernel $K$-means") == "Kernel K-means"
    assert plain_title("LLM\\timesMapReduce") == "LLM×MapReduce"
    assert plain_title("Earn $1 Million") == "Earn $1 Million"  # a single dollar sign is text
