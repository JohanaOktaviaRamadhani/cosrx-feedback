"""Automated insights & aggregation utilities for COSRX Feedback Pulse."""

from __future__ import annotations

import re
from typing import Any

import pandas as pd

from src.absa import ASPECT_COLUMNS

SHORT_PRODUCT_MAP: dict[int, str] = {
    6383: "Advanced Snail 92",
    19048: "Aloe Sun Cream",
}

DURATION_ORDER: tuple[str, ...] = (
    "Less than 1 Week",
    "1 Week - 1 Month",
    "1 - 3 Months",
    "3 - 6 Months",
    "6 Months - 1 Year",
    "More than 1 Year",
)

DEFAULT_CONTRAST_WORDS: tuple[str, ...] = (
    "tapi", "tetapi", "namun", "cuma", "hanya saja", "minus", "minusnya",
    "kekurangan", "kekurangannya", "kelemahan", "sayang", "sayangnya",
    "agak", "kurang", "kendala", "kendalanya",
)

DEFAULT_ISSUE_KEYWORDS: tuple[str, ...] = (
    "mahal", "pricey", "pricy", "kemahalan", "lengket", "sticky", "greasy",
    "berminyak", "oily", "white cast", "whitecast", "abu-abu", "pilling",
    "menggumpal", "lama meresap", "lama nyerap", "susah meresap", "jar",
    "spatula", "higienis", "bocor", "berat", "dempul", "perih", "cekit",
    "iritasi", "bruntusan", "jerawat", "breakout", "kusam", "komedo",
    "menyengat", "boros", "travel friendly", "kurang cocok",
)

_FALSE_POS_GUARD = re.compile(
    r"\b(kurang\s+dari|kurang\s+dr|"
    r"(?:tidak|tak|nggak|enggak|gak|ga|no|tanpa|bebas|anti)\s+"
    r"(?:ada\s+)?(?:white\s*cast|lengket|sticky|greasy|berminyak|oily|pilling|breakout|perih|kusam|berat|iritasi|bruntusan|jerawat))\b",
    flags=re.IGNORECASE,
)


def build_weakness_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate mean star and <=2 star counts across 4 aspects for each SKU."""
    rows: list[dict[str, Any]] = []
    for (pid, pname), grp in df.groupby(["product_id", "product_name"]):
        short_name = SHORT_PRODUCT_MAP.get(int(pid), pname)
        for aspect, star_col in ASPECT_COLUMNS.items():
            valid = grp[star_col].dropna()
            if valid.empty:
                continue
            low_cnt = int((valid <= 2).sum())
            rows.append(
                {
                    "product_id": int(pid),
                    "product_name": pname,
                    "product_short": short_name,
                    "aspect": aspect,
                    "n_valid": int(len(valid)),
                    "mean_star": round(float(valid.mean()), 3),
                    "count_le_2": low_cnt,
                    "pct_le_2": round(low_cnt / len(valid) * 100, 2),
                }
            )
    return pd.DataFrame(rows)


def breakdown_by_skin_type(
    df: pd.DataFrame,
    product_id: int | None = None,
) -> pd.DataFrame:
    """Compute mean aspect ratings grouped by `primary_skin_type`."""
    work = df if product_id is None else df[df["product_id"] == product_id]
    if work.empty or "primary_skin_type" not in work.columns:
        return pd.DataFrame()

    star_cols = list(ASPECT_COLUMNS.values())
    grouped = (
        work.groupby(["product_id", "product_name", "primary_skin_type"])
        .agg(
            review_count=("details", "count"),
            **{col: (col, "mean") for col in star_cols},
        )
        .reset_index()
    )
    for col in star_cols:
        grouped[col] = grouped[col].round(3)
    return grouped


def breakdown_by_duration(
    df: pd.DataFrame,
    product_id: int | None = None,
) -> pd.DataFrame:
    """Compute mean aspect ratings grouped by `duration_of_used` in logical order."""
    work = df if product_id is None else df[df["product_id"] == product_id]
    if work.empty or "duration_of_used" not in work.columns:
        return pd.DataFrame()

    work = work[work["duration_of_used"].isin(DURATION_ORDER)].copy()
    if work.empty:
        return pd.DataFrame()

    star_cols = list(ASPECT_COLUMNS.values())
    grouped = (
        work.groupby(["product_id", "product_name", "duration_of_used"])
        .agg(
            review_count=("details", "count"),
            **{col: (col, "mean") for col in star_cols},
        )
        .reset_index()
    )
    for col in star_cols:
        grouped[col] = grouped[col].round(3)

    order_map = {d: i for i, d in enumerate(DURATION_ORDER)}
    grouped["_order"] = grouped["duration_of_used"].map(order_map)
    grouped = grouped.sort_values(["product_id", "_order"]).drop(columns=["_order"]).reset_index(drop=True)
    return grouped


def extract_hidden_complaints(
    df: pd.DataFrame,
    product_id: int | None = None,
    contrast_words: tuple[str, ...] = DEFAULT_CONTRAST_WORDS,
    issue_keywords: tuple[str, ...] = DEFAULT_ISSUE_KEYWORDS,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Identify strictly positive reviews containing contrast cues + concrete issue keywords.

    Criteria:
    1. All available aspect star ratings >= 4 AND `is_recommended == 'yes'`.
    2. Text contains a contrast cue AND a concrete skincare issue keyword after
       stripping time expressions ('kurang dari') and negated praises ('tidak white cast').

    Returns:
        (summary_df, hidden_df)
    """
    work = df.copy() if product_id is None else df[df["product_id"] == product_id].copy()
    if work.empty:
        return pd.DataFrame(), work

    contrast_pat = re.compile(r"\b(" + "|".join(map(re.escape, contrast_words)) + r")\b", flags=re.IGNORECASE)
    issue_pat = re.compile(r"\b(" + "|".join(map(re.escape, issue_keywords)) + r")\b", flags=re.IGNORECASE)
    star_cols = list(ASPECT_COLUMNS.values())

    work["is_strict_positive"] = (work[star_cols].fillna(5) >= 4).all(axis=1) & (work["is_recommended"] == "yes")

    sanitized = work["details"].fillna("").astype(str).apply(lambda x: _FALSE_POS_GUARD.sub(" ", x))
    work["has_contrast"] = sanitized.apply(lambda x: bool(contrast_pat.search(x)))
    work["has_issue_keyword"] = sanitized.apply(lambda x: bool(issue_pat.search(x)))
    work["is_hidden_complaint"] = work["is_strict_positive"] & work["has_contrast"] & work["has_issue_keyword"]

    summary = (
        work.groupby(["product_id", "product_name"])
        .agg(
            total_reviews=("details", "count"),
            strict_positive_reviews=("is_strict_positive", "sum"),
            hidden_complaints=("is_hidden_complaint", "sum"),
        )
        .reset_index()
    )
    summary["product_short"] = summary["product_id"].map(SHORT_PRODUCT_MAP).fillna(summary["product_name"])
    summary["pct_hidden_of_positive"] = (
        summary["hidden_complaints"] / summary["strict_positive_reviews"].clip(lower=1) * 100
    ).round(2)
    summary["pct_hidden"] = (summary["hidden_complaints"] / summary["total_reviews"] * 100).round(2)

    hidden_df = work[work["is_hidden_complaint"]].copy()
    return summary, hidden_df


def generate_priority_recommendations(
    df: pd.DataFrame,
    phrases_df: pd.DataFrame | None = None,
) -> list[dict[str, Any]]:
    """Build data-driven priority recommendations from Weakness Matrix & hidden complaints."""
    matrix = build_weakness_matrix(df)
    hc_summary, _ = extract_hidden_complaints(df)
    hc_map = hc_summary.set_index("product_id").to_dict(orient="index") if not hc_summary.empty else {}

    recs: list[dict[str, Any]] = []
    for pid, prod_grp in matrix.groupby("product_id"):
        weakest = prod_grp.sort_values(["mean_star", "pct_le_2"], ascending=[True, False]).iloc[0]
        second_weakest = (
            prod_grp.sort_values(["mean_star", "pct_le_2"], ascending=[True, False]).iloc[1]
            if len(prod_grp) > 1
            else None
        )
        hc_info = hc_map.get(pid, {})
        top_phrases: list[str] = []
        if phrases_df is not None and not phrases_df.empty:
            sub_p = phrases_df[
                (phrases_df["product_id"] == pid) & (phrases_df["aspect"] == weakest["aspect"])
            ]
            top_phrases = sub_p["phrase"].head(5).tolist()

        recs.append(
            {
                "product_id": int(pid),
                "product_name": str(weakest["product_name"]),
                "product_short": str(weakest["product_short"]),
                "weakest_aspect": str(weakest["aspect"]),
                "weakest_mean_star": float(weakest["mean_star"]),
                "weakest_pct_le_2": float(weakest["pct_le_2"]),
                "second_weakest_aspect": str(second_weakest["aspect"]) if second_weakest is not None else None,
                "second_weakest_mean_star": float(second_weakest["mean_star"]) if second_weakest is not None else None,
                "hidden_complaint_pct": float(hc_info.get("pct_hidden", 0.0)),
                "top_complaint_phrases": top_phrases,
            }
        )

    return recs
