"""Tests du pipeline de scoring (préparation, segmentation, modèle)."""
import json

import pandas as pd
import pytest

from conftest import ROOT
from pipeline import add_customer_segments, load_and_clean_data, train_and_score, write_model_card

RAW_CSV = ROOT / "data" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"


@pytest.fixture(scope="module")
def clean_df():
    return load_and_clean_data(RAW_CSV)


@pytest.fixture(scope="module")
def trained(clean_df):
    return train_and_score(add_customer_segments(clean_df))


def test_nettoyage(clean_df):
    assert len(clean_df) == 7043
    assert clean_df["TotalCharges"].isna().sum() == 0
    assert set(clean_df["Churn_Flag"].unique()) == {0, 1}
    assert clean_df["Active_Services_Count"].between(0, 7).all()


def test_segments(clean_df):
    seg = add_customer_segments(clean_df)
    assert seg["Segment_Client"].nunique() == 4
    assert seg["Segment_Client"].notna().all()


def test_scores(trained):
    scored, _, _ = trained
    assert len(scored) == 7043
    assert scored["Churn_Probability"].between(0, 1).all()
    assert scored["Churn_Probability"].is_monotonic_decreasing
    assert set(scored["Risk_Level"].unique()) <= {"Faible", "Moyen", "Élevé"}
    expected = (scored["MonthlyCharges"] * scored["Churn_Probability"]).round(2)
    pd.testing.assert_series_equal(
        scored["Expected_Monthly_Revenue_At_Risk"], expected, check_names=False, atol=0.01
    )


def test_performances_minimales(trained):
    """Garde-fou : la CI échoue si le modèle se dégrade nettement."""
    _, metrics, _ = trained
    assert metrics["roc_auc"] >= 0.82
    assert metrics["pr_auc"] >= 0.60
    assert metrics["recall_top20pct"] >= 0.45


def test_model_card(trained, tmp_path):
    _, metrics, run_details = trained
    out = tmp_path / "model_metrics.json"
    write_model_card(out, metrics, run_details)
    card = json.loads(out.read_text(encoding="utf-8"))
    assert card["metrics"] == metrics
    assert len(card["top_features"]) == 10
