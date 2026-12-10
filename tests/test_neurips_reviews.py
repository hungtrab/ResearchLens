from scripts.crawl_neurips_reviews import listed, reviews_of
from scripts.evaluate_review_sections import sentences, word_label

PAGE = """<html><body><h3>A graph paper</h3><hr>
<h3>Review 1</h3>
<p><u><b>Summary and Contributions</b></u>: The paper proposes a new pooling layer for graphs.</p>
<p><u><b>Strengths</b></u>: The experiments are thorough and convincing.<br>The writing is clear.</p>
<p><u><b>Weaknesses</b></u>: The method is not compared with &quot;DiffPool&quot; at all.</p>
<p><u><b>Reproducibility</b></u>: Yes</p>
<h3>Review 2</h3>
<p><u><b>Clarity</b></u>: The second section is hard to follow for a reader.</p>
</body><footer>Report an Issue</footer></html>"""


def test_a_review_page_splits_into_reviews_and_sections():
    reviews = reviews_of(PAGE)
    assert [list(r) for r in reviews] == [
        ["Summary and Contributions", "Strengths", "Weaknesses", "Reproducibility"], ["Clarity"]]
    assert reviews[0]["Strengths"] == "The experiments are thorough and convincing.\nThe writing is clear."
    assert reviews[0]["Weaknesses"] == 'The method is not compared with "DiffPool" at all.'
    assert reviews[1]["Clarity"] == "The second section is hard to follow for a reader."


def test_the_index_lists_hash_and_title():
    index = ('<a title="paper title" href="/paper_files/paper/2020/hash/00ab12-Abstract.html">Graph &amp; Pooling</a>'
             '<a href="/paper_files/paper/2020/file/00ab12-Paper.pdf">Paper</a>')
    assert listed(index) == [("00ab12", "Graph & Pooling")]


def test_sentences_take_their_label_from_the_section():
    rows = sentences([{"hash": "h", "reviews": reviews_of(PAGE)}])
    assert [(r["section"], r["text"]) for r in rows] == [
        ("Summary and Contributions", "The paper proposes a new pooling layer for graphs."),
        ("Strengths", "The experiments are thorough and convincing."),
        ("Weaknesses", 'The method is not compared with "DiffPool" at all.'),
        ("Clarity", "The second section is hard to follow for a reader.")]  # "The writing is clear." has four words
    assert [word_label(s) for s in (2, -1, 0)] == ["positive", "negative", "objective"]
