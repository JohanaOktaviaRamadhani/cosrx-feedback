"""Aspect-Based Sentiment Analysis (ABSA) module for COSRX Feedback Pulse.

Labeling Scheme (explicit binary scheme):
    For each of the 4 Sociolla aspect star ratings
    (`star_effectiveness`, `star_packaging`, `star_texture`, `star_value_for_money`):
        - star <= 3 : "Perlu Perhatian"
        - star >= 4 : "Positif"
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    f1_score,
    fbeta_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.preprocess import clean_text

ASPECT_COLUMNS: dict[str, str] = {
    "effectiveness": "star_effectiveness",
    "packaging": "star_packaging",
    "texture": "star_texture",
    "value_for_money": "star_value_for_money",
}

NEGATIVE_CLASS = "Perlu Perhatian"
POSITIVE_CLASS = "Positif"
SENTIMENT_LABELS: tuple[str, ...] = (NEGATIVE_CLASS, POSITIVE_CLASS)

LABELING_SCHEME: dict[str, str] = {
    NEGATIVE_CLASS: "star <= 3",
    POSITIVE_CLASS: "star >= 4",
}


def map_star_to_sentiment(star: float | int) -> str:
    """Map a 1-5 star rating to binary sentiment ('Perlu Perhatian' vs 'Positif')."""
    if star <= 3:
        return NEGATIVE_CLASS
    return POSITIVE_CLASS


def build_aspect_pipeline() -> Pipeline:
    """Create a lightweight TF-IDF + balanced LogisticRegression pipeline."""
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=12000,
                    sublinear_tf=True,
                ),
            ),
            (
                "clf",
                LogisticRegression(
                    class_weight="balanced",
                    C=1.0,
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ]
    )


def train_and_evaluate_absa(
    df: pd.DataFrame,
    models_dir: str | Path = "models",
    text_col: str = "details",
    test_size: float = 0.2,
    random_state: int = 42,
) -> dict[str, Any]:
    """Train one binary TF-IDF + LogisticRegression classifier per aspect and save artifacts."""
    out_dir = Path(models_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    work_df = df.copy()
    work_df["clean_details"] = work_df[text_col].apply(clean_text)
    work_df = work_df[work_df["clean_details"].str.len() > 0].reset_index(drop=True)

    aspect_metrics: dict[str, Any] = {}

    for aspect, star_col in ASPECT_COLUMNS.items():
        subset = work_df[work_df[star_col].notna()].copy()
        y = subset[star_col].astype(float).apply(map_star_to_sentiment)
        X = subset["clean_details"]

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=y,
        )

        pipeline = build_aspect_pipeline()
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)

        probs = pipeline.predict_proba(X_test)
        neg_idx = list(pipeline.classes_).index(NEGATIVE_CLASS)
        neg_prob = probs[:, neg_idx]
        y_bin = (y_test == NEGATIVE_CLASS).astype(int)
        pred_bin = (y_pred == NEGATIVE_CLASS).astype(int)

        macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
        weighted_f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
        att_f2 = float(fbeta_score(y_bin, pred_bin, beta=2, zero_division=0))
        pr_auc = float(average_precision_score(y_bin, neg_prob))

        prec, rec, f1_cls, sup = precision_recall_fscore_support(
            y_test,
            y_pred,
            labels=list(SENTIMENT_LABELS),
            zero_division=0,
        )
        per_class = {}
        for idx, lbl in enumerate(SENTIMENT_LABELS):
            per_class[lbl] = {
                "precision": round(float(prec[idx]), 4),
                "recall": round(float(rec[idx]), 4),
                "f1": round(float(f1_cls[idx]), 4),
                "support": int(sup[idx]),
            }

        report_dict = classification_report(
            y_test, y_pred, labels=list(SENTIMENT_LABELS), output_dict=True, zero_division=0
        )

        model_path = out_dir / f"absa_{aspect}.joblib"
        joblib.dump(pipeline, model_path)

        aspect_metrics[aspect] = {
            "star_column": star_col,
            "model_file": model_path.name,
            "n_total": int(len(subset)),
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "macro_f1": round(macro_f1, 4),
            "weighted_f1": round(weighted_f1, 4),
            "attention_precision": per_class[NEGATIVE_CLASS]["precision"],
            "attention_recall": per_class[NEGATIVE_CLASS]["recall"],
            "attention_f1": per_class[NEGATIVE_CLASS]["f1"],
            "attention_f2": round(att_f2, 4),
            "pr_auc": round(pr_auc, 4),
            "per_class": per_class,
            "accuracy": round(float(report_dict.get("accuracy", 0.0)), 4),
        }

    metrics_payload: dict[str, Any] = {
        "model_type": "Binary TF-IDF (1-2 gram) + LogisticRegression (class_weight='balanced')",
        "labeling_scheme": LABELING_SCHEME,
        "test_size": test_size,
        "random_state": random_state,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "aspects": aspect_metrics,
    }

    metrics_path = out_dir / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2, ensure_ascii=False)

    return metrics_payload


def load_absa_models(models_dir: str | Path = "models") -> dict[str, Pipeline]:
    """Load trained per-aspect ABSA pipelines from `models_dir`."""
    m_dir = Path(models_dir)
    models: dict[str, Pipeline] = {}
    for aspect in ASPECT_COLUMNS:
        model_path = m_dir / f"absa_{aspect}.joblib"
        if model_path.exists():
            models[aspect] = joblib.load(model_path)
    return models


def load_metrics(models_dir: str | Path = "models") -> dict[str, Any]:
    """Load evaluation metrics from `models/metrics.json`."""
    metrics_path = Path(models_dir) / "metrics.json"
    if not metrics_path.exists():
        return {}
    with open(metrics_path, "r", encoding="utf-8") as f:
        return json.load(f)


def predict_aspects(
    texts: list[str] | pd.Series,
    models: dict[str, Pipeline],
) -> pd.DataFrame:
    """Predict binary sentiment and 'Perlu Perhatian' probability across all loaded aspects."""
    cleaned = [clean_text(t) for t in texts]
    rows: list[dict[str, Any]] = []

    for txt in cleaned:
        row: dict[str, Any] = {"clean_text": txt}
        if not txt:
            for aspect in models:
                row[f"{aspect}_sentiment"] = POSITIVE_CLASS
                row[f"{aspect}_risk_prob"] = 0.0
                row[f"{aspect}_confidence"] = 0.0
            rows.append(row)
            continue

        for aspect, pipe in models.items():
            probs = pipe.predict_proba([txt])[0]
            classes = list(pipe.classes_)
            best_idx = int(np.argmax(probs))
            neg_idx = classes.index(NEGATIVE_CLASS) if NEGATIVE_CLASS in classes else None
            row[f"{aspect}_sentiment"] = classes[best_idx]
            row[f"{aspect}_risk_prob"] = round(float(probs[neg_idx]), 4) if neg_idx is not None else 0.0
            row[f"{aspect}_confidence"] = round(float(probs[best_idx]), 4)
        rows.append(row)

    return pd.DataFrame(rows)


if __name__ == "__main__":
    data_file = Path("data/processed/cosrx_reviews_clean.csv")
    if data_file.exists():
        reviews_df = pd.read_csv(data_file)
        summary = train_and_evaluate_absa(reviews_df, models_dir="models")
        print(json.dumps(summary["aspects"], indent=2))
    else:
        print(f"Dataset not found at {data_file}")
