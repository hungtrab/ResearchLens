"""The scoring of the labels by hand, on made up sheets."""
import numpy as np
import pytest

from scripts.hand_labels import citation_check, read, review_check


def test_read_accepts_first_letters_and_refuses_a_missing_label(tmp_path):
    path = tmp_path / "sheet.csv"
    path.write_text("id,text,label\nc000,A sentence.,P\nc001,Another one., objective \n")
    assert read(path) == {"c000": "positive", "c001": "objective"}
    path.write_text("id,text,label\nc000,A sentence.,\n")
    with pytest.raises(AssertionError, match="c000"):
        read(path)


def test_citation_check_counts_the_first_member_on_shared_sentences():
    rows = [dict(id=f"c{i:03}", paper_id=f"P{i % 7}", text="We use [1].", app="objective") for i in range(60)]
    first = {r["id"]: "objective" for r in rows[:55]} | {"c000": "positive"}
    second = {r["id"]: "objective" for r in rows[:50] + rows[55:]} | {"c000": "negative"}
    rows[0]["app"] = "positive"
    result = citation_check(rows, first, second, phrases={})
    assert result["label_counts"] == {"positive": 1, "objective": 59}
    assert 0 < result["kappa_shared"] < 1
    assert result["summary"]["app"]["macro_f1"] > result["summary"]["polar_phrases"]["macro_f1"]
    assert not result["app_switches_to_polar_phrases"]


def test_review_check_compares_each_section_with_the_labels_by_hand():
    sections = ["Summary and Contributions", "Strengths", "Weaknesses"]
    rows = [dict(id=f"r{i:03}", paper_id=f"N{i % 5}", section=sections[i % 3]) for i in range(30)]
    by_hand = {r["id"]: {"Summary and Contributions": "objective", "Strengths": "positive",
                         "Weaknesses": "negative"}[r["section"]] for r in rows}
    by_hand.update(r002="objective", r005="objective")  # two Weaknesses sentences are not negative by hand
    predicted = np.array([by_hand[r["id"]] for r in rows])
    result = review_check(rows, by_hand, predicted)
    shares = {s: v["share"] for s, v in result["same_as_section"].items()}
    assert shares == {"Summary and Contributions": 1.0, "Strengths": 1.0, "Weaknesses": 0.8}
    assert result["classifier_against_hand"]["macro_f1"] == 1.0
    assert result["classifier_against_sections"]["macro_f1"] < 1.0
