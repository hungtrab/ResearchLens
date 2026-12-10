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
    path.write_bytes("id,text,label\nc000,A na\u00efve baseline.,n\n".encode("cp1252"))  # saved by a spreadsheet
    assert read(path) == {"c000": "negative"}


def sheets(second_on_shared=None):
    """The app calls 20 sentences negative and 4 of them are, by hand. Every fifth sentence is labeled by both members,
    who differ on one of them unless the second member gives the shared sentences other labels. Also returns the labels
    by hand, for a method that always finds them."""
    rows = [dict(id=f"c{i:03}", paper_id=f"P{i % 7}", text="We use [1].", weight=2.0,
                 stratum="app negative" if i < 20 else "both objective",
                 app="negative" if i < 20 else "objective", phrases="objective",
                 who="both" if i % 5 == 0 else 1 + i % 2) for i in range(60)]
    hand = {r["id"]: "negative" if r["id"] in ("c010", "c015", "c016", "c017") else "objective" for r in rows}
    first = {r["id"]: hand[r["id"]] for r in rows if r["who"] in ("both", 1)}
    second = {r["id"]: hand[r["id"]] for r in rows if r["who"] in ("both", 2)} | {"c020": "positive"}
    second |= {r["id"]: second_on_shared for r in rows if second_on_shared and r["who"] == "both"}
    return rows, first, second, [hand[r["id"]] for r in rows]


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.UndefinedMetricWarning")  # samples where both agree on one label
def test_citation_check_hides_a_label_whose_precision_is_low():
    rows, first, second, _ = sheets()
    result = citation_check(rows, first, second, ["objective"] * len(rows))
    assert result["label_counts"] == {"objective": 56, "negative": 4}  # the first member counts where both label
    assert result["agreement"]["raw"]["value"] == pytest.approx(11 / 12)
    assert result["precision"]["app"]["negative"]["value"] == pytest.approx(0.2)
    assert result["labels_consistent"] and result["beat_the_app"] == []
    assert result["app_uses"] == "app" and result["app_hides"] == ["negative"]


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.UndefinedMetricWarning")
def test_citation_check_switches_to_a_method_that_beats_the_app():
    result = citation_check(*sheets())
    assert result["app_minus"]["sections"]["ci95"][1] < 0 and result["beat_the_app"] == ["sections"]
    assert result["app_uses"] == "sections" and result["app_hides"] == []


@pytest.mark.filterwarnings("ignore::sklearn.exceptions.UndefinedMetricWarning")
def test_citation_check_changes_nothing_when_the_members_disagree():
    result = citation_check(*sheets(second_on_shared="positive"))
    assert not result["labels_consistent"] and result["beat_the_app"] == []
    assert result["app_uses"] == "app" and result["app_hides"] == []


def test_review_check_compares_each_section_with_the_labels_by_hand():
    sections = ["Summary and Contributions", "Strengths", "Weaknesses"]
    rows = [dict(id=f"r{i:03}", paper_id=f"N{i % 5}", section=sections[i % 3], weight=1.0) for i in range(30)]
    by_hand = {r["id"]: {"Summary and Contributions": "objective", "Strengths": "positive",
                         "Weaknesses": "negative"}[r["section"]] for r in rows}
    by_hand.update(r002="objective", r005="objective")  # two Weaknesses sentences are not negative by hand
    predictions = {"tfidf_logreg": np.array([by_hand[r["id"]] for r in rows]),
                   "polar_phrases": np.array(["objective"] * len(rows))}
    result = review_check(rows, by_hand, predictions)
    shares = {s: v["value"] for s, v in result["same_as_section"].items()}
    assert shares == {"Summary and Contributions": 1.0, "Strengths": 1.0, "Weaknesses": 0.8}
    assert result["macro_f1_against_hand"]["tfidf_logreg"]["value"] == 1.0
    assert result["classifier_wins"] == ["polar_phrases"]
    assert result["classifier_against_sections"]["value"] < 1.0
