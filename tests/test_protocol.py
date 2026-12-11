"""Pruebas de riesgos reales: etiquetas, contaminación y comparación estadística."""
import numpy as np
import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score

from cordis.evaluation import _fast_scores, bootstrap, error_analysis
from cordis.part1_data import label_project, make_splits, metadata_features, parse_codes, taxonomy_lookup, text_group


@pytest.fixture
def lookup():
    rows = pd.DataFrame([
        ["/natural sciences", "natural sciences", 23, "/23"],
        ["/natural sciences/physical sciences", "physical sciences", 43, "/23/43"],
        ["/natural sciences/physical sciences/optics", "optics", 1000, "/23/43/1000"],
        ["/natural sciences/other natural sciences", "other natural sciences", np.nan, "/23/"],
    ], columns=["full_path", "title", "code", "full_code"])
    return taxonomy_lookup(rows)[0]


def test_first_valid_category_after_root_is_recovered(lookup):
    assert label_project(["23", "999999", "1000"], lookup)["label_l2"] == "43"
    assert label_project(["23"], lookup) is None
    assert label_project(["999999"], lookup) is None


def test_parser_does_not_execute_code():
    assert parse_codes("__import__('os').system('echo injected')") == []
    assert parse_codes("[23, 1000]") == ["23", "1000"]
    assert parse_codes(np.nan) == []


def test_splits_keep_duplicate_text_together_and_are_reproducible():
    rows = []
    for c in ["a", "b"]:
        for i in range(20):
            rows.append({"projectID": f"{c}{i:02d}", "label_l2": c, "text_group": text_group(f"{c} text {i}")})
    rows.append({"projectID": "z99", "label_l2": "b", "text_group": rows[0]["text_group"]})
    df = pd.DataFrame(rows)
    df["split"], rare = make_splits(df, 42)
    again, _ = make_splits(df, 42)
    assert df.split.equals(again)
    assert df.groupby("text_group").split.nunique().max() == 1
    assert set(df.split) == {"train", "validation", "test"}
    assert set(df[df.split.eq("train")].label_l2) == {"a", "b"}
    assert not rare


def test_invalid_split_proportions_are_rejected():
    with pytest.raises(ValueError):
        make_splits(pd.DataFrame(), 42, 0.8, 0.2, 0.2)


def test_tfidf_does_not_learn_test_only_terms():
    vectorizer = TfidfVectorizer().fit(["solar photon research", "medical clinical research"])
    matrix = vectorizer.transform(["testsecret photon"])
    assert "testsecret" not in vectorizer.vocabulary_
    assert matrix.nnz == 1


def test_metadata_does_not_include_theme_or_outcomes():
    df = pd.DataFrame({"totalCost": [0, -1], "ecMaxContribution": [10, 20],
                       "startDate": ["2020-01-01", None], "endDate": ["2021-01-01", None],
                       "countryContr": ["ES|1 FR|2 ES;ES|3", "DE|1"], "coordinatorCountry": ["ES", "DE"],
                       "topic_title": ["answer", "answer"], "euroSciVocCode": ["[43]", "[35]"]})
    result = metadata_features(df)
    assert set(result) == {"log_cost", "log_contribution", "duration_days", "n_countries", "coordinatorCountry"}
    assert result.loc[0, "log_cost"] == 0
    assert np.isnan(result.loc[1, "log_cost"])
    assert result.loc[0, "n_countries"] == 2
    assert result.loc[0, "duration_days"] == 366


def test_fast_macro_f1_matches_sklearn_including_absent_classes():
    y, pred = np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1])
    score = _fast_scores(y, pred, 3)
    assert np.isclose(score[1], f1_score(y, pred, labels=[0, 1, 2], average="macro", zero_division=0))


def test_paired_bootstrap_identical_models_has_zero_difference():
    y = ["a", "a", "b", "b", "a", "b"]
    pred = ["a", "b", "b", "a", "a", "b"]
    intervals, pairs = bootstrap(y, {"one": pred, "two": pred}, ["a", "b"], [1, 1, 2, 3, 4, 5], 100, 42)
    assert intervals["one"] == intervals["two"]
    assert pairs[0]["ci95_low"] == pairs[0]["ci95_high"] == 0
    assert not pairs[0]["excludes_zero"]


def test_discarded_label_and_sibling_errors_have_correct_denominator():
    df = pd.DataFrame({"label_l2": ["a", "a", "b"], "all_l2": [["a", "b"], ["a"], ["b"]]})
    result = error_analysis(df, ["b", "c", "b"], 2, {"a": "x", "b": "x", "c": "y"})
    assert result["n_errors"] == 2
    assert result["fraction_errors_in_discarded_labels"] == 0.5
    assert result["fraction_errors_same_parent"] == 0.5
