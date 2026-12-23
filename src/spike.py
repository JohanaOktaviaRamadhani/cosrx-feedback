"""Complaint spike detection module for COSRX Feedback Pulse."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from src.absa import ASPECT_COLUMNS

STATUS_AMAN = "🟢 Aman"
STATUS_WASPADA = "🟡 Waspada"
STATUS_LONJAKAN = "🔴 Lonjakan"

STATUS_RANK: dict[str, int] = {
    STATUS_AMAN: 0,
    STATUS_WASPADA: 1,
    STATUS_LONJAKAN: 2,
}


def _prepare_period_column(df: pd.DataFrame, freq: str = "M") -> pd.Series:
    """Parse `created_at` and convert to period strings (e.g. '2020-03' or '2020Q1')."""
    dt = pd.to_datetime(df["created_at"], format="ISO8601", utc=True, errors="coerce")
    return dt.dt.tz_localize(None).dt.to_period(freq).astype(str)


def compute_rolling_aspect_spikes(
    df: pd.DataFrame,
    product_id: int | None = None,
    freq: str = "M",
    baseline_window: int = 6,
    min_reviews: int = 10,
    warning_z: float = 1.5,
    spike_z: float = 2.5,
    warning_ratio: float = 0.05,
    spike_ratio: float = 0.10,
) -> pd.DataFrame:
    """Compute per-period complaint ratios, rolling baselines, and spike statuses.

    A complaint is defined as an aspect star rating <= 2.
    """
    work = df.copy()
    if product_id is not None:
        work = work[work["product_id"] == product_id].copy()

    if work.empty:
        return pd.DataFrame(
            columns=[
                "product_id",
                "product_name",
                "period",
                "aspect",
                "total_reviews",
                "complaint_count",
                "complaint_ratio",
                "baseline_ratio",
                "baseline_std",
                "z_score",
                "status",
            ]
        )

    work["period"] = _prepare_period_column(work, freq=freq)
    work = work[work["period"] != "NaT"].copy()

    records: list[dict[str, Any]] = []
    for (pid, pname), prod_grp in work.groupby(["product_id", "product_name"]):
        for aspect, star_col in ASPECT_COLUMNS.items():
            valid = prod_grp[prod_grp[star_col].notna()].copy()
            if valid.empty:
                continue
            valid["is_complaint"] = valid[star_col] <= 2

            ts = (
                valid.groupby("period")
                .agg(
                    total_reviews=("is_complaint", "count"),
                    complaint_count=("is_complaint", "sum"),
                )
                .reset_index()
                .sort_values("period")
            )
            ts["complaint_ratio"] = ts["complaint_count"] / ts["total_reviews"]
            ts["baseline_ratio"] = (
                ts["complaint_ratio"]
                .shift(1)
                .rolling(window=baseline_window, min_periods=2)
                .mean()
            )
            ts["baseline_std"] = (
                ts["complaint_ratio"]
                .shift(1)
                .rolling(window=baseline_window, min_periods=2)
                .std()
            )

            for _, row in ts.iterrows():
                total = int(row["total_reviews"])
                c_cnt = int(row["complaint_count"])
                ratio = float(row["complaint_ratio"])
                base = row["baseline_ratio"]
                std = row["baseline_std"]

                if pd.isna(base):
                    z_val = 0.0
                    base_val = np.nan
                    std_val = np.nan
                else:
                    base_val = float(base)
                    std_val = float(std) if pd.notna(std) else 0.0
                    denom = max(std_val, 0.01)
                    z_val = (ratio - base_val) / denom

                if total < min_reviews:
                    status = STATUS_AMAN
                elif (z_val >= spike_z and ratio >= warning_ratio) or ratio >= spike_ratio:
                    status = STATUS_LONJAKAN
                elif (z_val >= warning_z and ratio >= 0.03) or ratio >= warning_ratio:
                    status = STATUS_WASPADA
                else:
                    status = STATUS_AMAN

                records.append(
                    {
                        "product_id": int(pid),
                        "product_name": pname,
                        "period": row["period"],
                        "aspect": aspect,
                        "total_reviews": total,
                        "complaint_count": c_cnt,
                        "complaint_ratio": round(ratio, 4),
                        "baseline_ratio": round(base_val, 4) if pd.notna(base_val) else None,
                        "baseline_std": round(std_val, 4) if pd.notna(std_val) else None,
                        "z_score": round(float(z_val), 3),
                        "status": status,
                    }
                )

    result = pd.DataFrame(records)
    if not result.empty:
        result = result.sort_values(["product_id", "period", "aspect"]).reset_index(drop=True)
    return result


def evaluate_spike_alert(
    df: pd.DataFrame,
    product_id: int | None = None,
    target_period: str | None = None,
    freq: str = "M",
    baseline_window: int = 6,
    min_reviews: int = 10,
    max_evidence: int = 3,
    **thresholds: Any,
) -> dict[str, Any]:
    """Evaluate spike alert status for a target/latest period and attach evidence reviews."""
    ts_df = compute_rolling_aspect_spikes(
        df,
        product_id=product_id,
        freq=freq,
        baseline_window=baseline_window,
        min_reviews=min_reviews,
        **thresholds,
    )

    if ts_df.empty:
        return {
            "status": STATUS_AMAN,
            "product_id": product_id,
            "product_name": None,
            "period": target_period,
            "trigger_aspect": None,
            "complaint_ratio": 0.0,
            "baseline_ratio": None,
            "total_reviews": 0,
            "complaint_count": 0,
            "evidence_reviews": [],
            "aspect_breakdown": [],
        }

    chosen_period = target_period or str(ts_df["period"].max())
    period_rows = ts_df[ts_df["period"] == chosen_period].copy()
    if period_rows.empty:
        chosen_period = str(ts_df["period"].max())
        period_rows = ts_df[ts_df["period"] == chosen_period].copy()

    period_rows["rank"] = period_rows["status"].map(STATUS_RANK).fillna(0)
    top_row = period_rows.sort_values(
        ["rank", "complaint_ratio", "complaint_count"], ascending=[False, False, False]
    ).iloc[0]

    trigger_aspect = str(top_row["aspect"])
    trigger_pid = int(top_row["product_id"])
    star_col = ASPECT_COLUMNS[trigger_aspect]

    work = df.copy()
    work["period"] = _prepare_period_column(work, freq=freq)
    evidence_mask = (
        (work["product_id"] == trigger_pid)
        & (work["period"] == chosen_period)
        & (work[star_col].notna())
        & (work[star_col] <= 2)
    )
    evidence_df = (
        work.loc[evidence_mask, ["created_at", star_col, "details", "primary_skin_type"]]
        .sort_values("created_at", ascending=False)
        .head(max_evidence)
    )
    evidence_reviews = [
        {
            "created_at": str(r["created_at"]),
            "star": int(r[star_col]),
            "primary_skin_type": r.get("primary_skin_type", "Tidak Diketahui"),
            "details": str(r["details"]),
        }
        for _, r in evidence_df.iterrows()
    ]

    return {
        "status": str(top_row["status"]),
        "product_id": trigger_pid,
        "product_name": str(top_row["product_name"]),
        "period": chosen_period,
        "trigger_aspect": trigger_aspect,
        "complaint_ratio": float(top_row["complaint_ratio"]),
        "baseline_ratio": top_row["baseline_ratio"],
        "z_score": float(top_row["z_score"]),
        "total_reviews": int(top_row["total_reviews"]),
        "complaint_count": int(top_row["complaint_count"]),
        "evidence_reviews": evidence_reviews,
        "aspect_breakdown": period_rows.drop(columns=["rank"]).to_dict(orient="records"),
    }
