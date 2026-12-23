"""End-to-end pipeline & Streamlit AppTest suite for COSRX Feedback Pulse."""

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.absa import load_absa_models, load_metrics, map_star_to_sentiment, predict_aspects
from src.insights import build_weakness_matrix, extract_hidden_complaints
from src.preprocess import clean_text
from src.spike import STATUS_AMAN, STATUS_LONJAKAN, STATUS_WASPADA, evaluate_spike_alert

ROOT_DIR = Path(__file__).resolve().parent.parent
CLEAN_CSV = ROOT_DIR / "data" / "processed" / "cosrx_reviews_clean.csv"
MODELS_DIR = ROOT_DIR / "models"
DASHBOARD_PATH = ROOT_DIR / "app" / "dashboard.py"


def test_clean_dataset_schema_and_standardization():
    assert CLEAN_CSV.exists(), "Cleaned dataset must exist"
    df = pd.read_csv(CLEAN_CSV)
    assert len(df) == 8316
    assert set(df["is_recommended"].dropna().unique()) == {"yes", "no"}
    assert "primary_skin_type" in df.columns
    skin_cols = [c for c in df.columns if c.startswith("skin_") and c != "skin_types"]
    assert len(skin_cols) >= 10
    assert df["created_at"].notna().all()


def test_preprocess_edge_cases():
    assert clean_text(None) == ""
    assert clean_text(float("nan")) == ""
    assert clean_text("   ") == ""
    out = clean_text("Produknya bagusss bgt yg ga bikin white cast & pilling!")
    assert "bagus" in out
    assert "banget" in out
    assert "yang" in out
    assert "tidak" in out
    assert "white cast" in out
    assert "pilling" in out


def test_absa_mapping_and_prediction():
    assert map_star_to_sentiment(1) == "Perlu Perhatian"
    assert map_star_to_sentiment(3) == "Perlu Perhatian"
    assert map_star_to_sentiment(4) == "Positif"
    assert map_star_to_sentiment(5) == "Positif"

    models = load_absa_models(MODELS_DIR)
    assert len(models) == 4
    metrics = load_metrics(MODELS_DIR)
    assert "aspects" in metrics

    preds = predict_aspects(
        ["Packaging jar kurang higienis dan agak mahal.", "", None],
        models,
    )
    assert len(preds) == 3
    assert preds.loc[0, "packaging_sentiment"] in {"Perlu Perhatian", "Positif"}
    assert 0.0 <= preds.loc[0, "packaging_risk_prob"] <= 1.0
    assert preds.loc[1, "packaging_risk_prob"] == 0.0


def test_spike_detection_triggers_lonjakan_on_synthetic_surge():
    rows = []
    for month_idx in range(1, 7):
        for r in range(20):
            rows.append(
                {
                    "product_id": 6383,
                    "product_name": "Advanced Snail 92 All in One Cream",
                    "created_at": f"2023-0{month_idx}-15T10:00:00Z",
                    "star_effectiveness": 5,
                    "star_packaging": 5,
                    "star_texture": 5,
                    "star_value_for_money": 5,
                    "details": "Bagus banget",
                    "primary_skin_type": "Kulit Kombinasi",
                }
            )
    # Month 7: inject 50% packaging complaints
    for r in range(20):
        rows.append(
            {
                "product_id": 6383,
                "product_name": "Advanced Snail 92 All in One Cream",
                "created_at": "2023-07-15T10:00:00Z",
                "star_effectiveness": 5,
                "star_packaging": 1 if r < 10 else 5,
                "star_texture": 5,
                "star_value_for_money": 5,
                "details": "Jar bocor dan tidak higienis" if r < 10 else "Oke",
                "primary_skin_type": "Kulit Kombinasi",
            }
        )

    syn_df = pd.DataFrame(rows)
    alert = evaluate_spike_alert(syn_df, product_id=6383, freq="M")
    assert alert["status"] == STATUS_LONJAKAN
    assert alert["trigger_aspect"] == "packaging"
    assert alert["complaint_ratio"] == pytest.approx(0.5)
    assert len(alert["evidence_reviews"]) > 0
    assert alert["status"] in {STATUS_AMAN, STATUS_WASPADA, STATUS_LONJAKAN}


def test_insights_hidden_complaints_negation_guard():
    df = pd.DataFrame(
        [
            {
                "product_id": 19048,
                "product_name": "Aloe Soothing Sun Cream SPF 50+ PA+++",
                "star_effectiveness": 5,
                "star_packaging": 5,
                "star_texture": 5,
                "star_value_for_money": 5,
                "is_recommended": "yes",
                "is_repurchase": "yes",
                "details": "Ringan banget tapi tidak ada white cast sama sekali!",
            },
            {
                "product_id": 19048,
                "product_name": "Aloe Soothing Sun Cream SPF 50+ PA+++",
                "star_effectiveness": 5,
                "star_packaging": 5,
                "star_texture": 4,
                "star_value_for_money": 4,
                "is_recommended": "yes",
                "is_repurchase": "maybe",
                "details": "Melembapkan tapi agak berminyak di kulitku.",
            },
        ]
    )
    matrix = build_weakness_matrix(df)
    assert len(matrix) == 4
    summary, hc_df = extract_hidden_complaints(df)
    assert int(summary["hidden_complaints"].iloc[0]) == 1
    assert len(hc_df) == 1
    assert "berminyak" in hc_df["details"].iloc[0]


def test_streamlit_dashboard_apptest():
    at = AppTest.from_file(str(DASHBOARD_PATH), default_timeout=30)
    at.run()
    assert not at.exception
    assert len(at.tabs) == 3
