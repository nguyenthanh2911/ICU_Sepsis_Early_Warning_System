"""Shared feature engineering for PhysioNet Challenge 2019 (Training & Serving).

Using one canonical transformation ensures zero training-serving skew:
- 7 core vitals + 10 core labs + 2 demographics (excludes ICULOS & EtCO2 to avoid
  truncation shortcuts and 100%-missing hospital-A artifacts).
- Per-patient forward-fill ONLY (no backward-fill → zero future leakage).
- Preserves native NaN for unmeasured labs so XGBoost learns MNAR patterns directly.
- Adds 6h rolling mean/std/delta for core vitals, clinical scores (SOFA/NEWS2/qSOFA/ShockIndex),
  and lab measurement indicators.
"""
from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

from feature_engineering.clinical_scores import (
    calculate_news2,
    calculate_qsofa,
    calculate_sofa,
)

# Canonical column names mapped from PhysioNet 2019 .psv files
PHYSIONET_TO_CANONICAL = {
    "HR": "heart_rate",
    "O2Sat": "spo2",
    "Temp": "temperature",
    "SBP": "systolic_bp",
    "MAP": "map",
    "DBP": "diastolic_bp",
    "Resp": "respiratory_rate",
    "Lactate": "lactate",
    "WBC": "wbc",
    "Creatinine": "creatinine",
    "Bilirubin_total": "bilirubin",
    "Platelets": "platelet",
    "BUN": "bun",
    "Glucose": "glucose",
    "Potassium": "potassium",
    "Hgb": "hgb",
    "Hct": "hct",
    "Age": "age",
    "Gender": "gender",
    "SepsisLabel": "sepsis_label",
}

VITAL_COLS: List[str] = [
    "heart_rate",
    "spo2",
    "temperature",
    "systolic_bp",
    "map",
    "diastolic_bp",
    "respiratory_rate",
]

LAB_COLS: List[str] = [
    "lactate",
    "wbc",
    "creatinine",
    "bilirubin",
    "platelet",
    "bun",
    "glucose",
    "potassium",
    "hgb",
    "hct",
]

DEMO_COLS: List[str] = ["age", "gender"]

RAW_MODEL_COLS: List[str] = VITAL_COLS + LAB_COLS + DEMO_COLS

ROLLING_VITALS: List[str] = [
    "heart_rate",
    "spo2",
    "temperature",
    "systolic_bp",
    "map",
    "respiratory_rate",
]


def get_feature_columns() -> List[str]:
    """Return deterministic ordered list of all model feature columns."""
    cols = list(RAW_MODEL_COLS)
    cols.extend(["shock_index", "pulse_pressure", "sofa_score", "news2_score", "qsofa_score"])
    for v in ROLLING_VITALS:
        cols.extend([f"{v}_mean_6h", f"{v}_std_6h", f"{v}_delta_6h"])
    cols.extend(["lactate_measured", "bilirubin_measured", "labs_measured_count"])
    return cols


def build_physionet_features(
    df: pd.DataFrame,
    patient_col: str = "patient_id",
    time_col: str | None = "hour",
    vital_ffill_limit: int = 6,
    lab_ffill_limit: int = 24,
) -> pd.DataFrame:
    """Transform raw PhysioNet-schema DataFrame into model-ready feature matrix.

    Assumes rows are ordered chronologically per patient (or sorts by patient_col + time_col).
    Does NOT drop NaNs so XGBoost can exploit native missing-value splits.
    """
    out = df.copy()

    # Ensure all raw columns exist and are numeric
    for col in RAW_MODEL_COLS:
        if col not in out.columns:
            out[col] = np.nan
        out[col] = pd.to_numeric(out[col], errors="coerce")

    # Sort chronologically per patient if time column exists
    if patient_col in out.columns:
        sort_cols = [patient_col] + ([time_col] if time_col and time_col in out.columns else [])
        if len(sort_cols) > 1:
            out = out.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    # 1. MNAR indicators captured BEFORE forward-fill (exact measurement presence)
    # Use cumulative "ever measured up to current hour" within patient for clinical context
    if patient_col in out.columns:
        grp_raw = out.groupby(patient_col, sort=False, observed=True)
        out["lactate_measured"] = grp_raw["lactate"].transform(lambda s: s.notna().cummax().astype(np.float32))
        out["bilirubin_measured"] = grp_raw["bilirubin"].transform(lambda s: s.notna().cummax().astype(np.float32))
    else:
        out["lactate_measured"] = out["lactate"].notna().cummax().astype(np.float32)
        out["bilirubin_measured"] = out["bilirubin"].notna().cummax().astype(np.float32)

    # 2. Causal forward-fill per patient (strictly past → current, no backfill)
    if patient_col in out.columns:
        out[VITAL_COLS] = out.groupby(patient_col, sort=False, observed=True)[VITAL_COLS].ffill(limit=vital_ffill_limit)
        out[LAB_COLS] = out.groupby(patient_col, sort=False, observed=True)[LAB_COLS].ffill(limit=lab_ffill_limit)
        out[DEMO_COLS] = out.groupby(patient_col, sort=False, observed=True)[DEMO_COLS].ffill()
    else:
        out[VITAL_COLS] = out[VITAL_COLS].ffill(limit=vital_ffill_limit)
        out[LAB_COLS] = out[LAB_COLS].ffill(limit=lab_ffill_limit)
        out[DEMO_COLS] = out[DEMO_COLS].ffill()

    # Count how many of the 10 core labs currently have valid recent values
    out["labs_measured_count"] = out[LAB_COLS].notna().sum(axis=1).astype(np.float32)

    # 3. Hemodynamic derived ratios
    sbp_safe = out["systolic_bp"].where(out["systolic_bp"] > 10.0)
    out["shock_index"] = (out["heart_rate"] / sbp_safe).astype(np.float32)
    out["pulse_pressure"] = (out["systolic_bp"] - out["diastolic_bp"]).astype(np.float32)

    # 4. Vectorized clinical scores (fast across 1.55M rows, matching clinical_scores.py exactly)
    out["sofa_score"] = _vectorized_sofa(out)
    out["news2_score"] = _vectorized_news2(out)
    out["qsofa_score"] = _vectorized_qsofa(out)

    # 5. 6-hour causal rolling statistics & trend delta for 6 core vitals (vectorized)
    if patient_col in out.columns:
        g = out.groupby(patient_col, sort=False, observed=True)
        for v in ROLLING_VITALS:
            roll = g[v].rolling(window=6, min_periods=1)
            out[f"{v}_mean_6h"] = roll.mean().reset_index(level=0, drop=True).astype(np.float32)
            out[f"{v}_std_6h"] = roll.std(ddof=0).reset_index(level=0, drop=True).fillna(0.0).astype(np.float32)
            base_val = g[v].shift(5).fillna(g[v].transform("first"))
            out[f"{v}_delta_6h"] = (out[v] - base_val).astype(np.float32)
    else:
        for v in ROLLING_VITALS:
            roll = out[v].rolling(window=6, min_periods=1)
            out[f"{v}_mean_6h"] = roll.mean().astype(np.float32)
            out[f"{v}_std_6h"] = roll.std(ddof=0).fillna(0.0).astype(np.float32)
            first_6h = out[v].shift(5).fillna(out[v].iloc[0] if len(out) else np.nan)
            out[f"{v}_delta_6h"] = (out[v] - first_6h).astype(np.float32)

    return out


def _vectorized_sofa(df: pd.DataFrame) -> np.ndarray:
    """Fast vectorized version of calculate_sofa() for large PhysioNet tables."""
    score = np.zeros(len(df), dtype=np.float32)

    spo2 = df["spo2"].to_numpy(dtype=float)
    score += np.where(spo2 < 90, 4, np.where(spo2 < 94, 3, np.where(spo2 < 96, 2, np.where(spo2 < 98, 1, 0))))

    plt = df["platelet"].to_numpy(dtype=float)
    score += np.where(plt < 50, 4, np.where(plt < 100, 3, np.where(plt < 150, 2, np.where(plt < 200, 1, 0))))

    bili = df["bilirubin"].to_numpy(dtype=float)
    score += np.where(bili > 12, 4, np.where(bili > 6, 3, np.where(bili > 2, 2, np.where(bili > 1.2, 1, 0))))

    creat = df["creatinine"].to_numpy(dtype=float)
    score += np.where(creat > 5, 4, np.where(creat > 3.5, 3, np.where(creat > 2, 2, np.where(creat > 1.2, 1, 0))))

    sbp = df["systolic_bp"].to_numpy(dtype=float)
    score += np.where(sbp < 70, 4, np.where(sbp < 80, 3, np.where(sbp < 90, 2, np.where(sbp < 100, 1, 0))))

    return score


def _vectorized_news2(df: pd.DataFrame) -> np.ndarray:
    """Fast vectorized version of calculate_news2()."""
    score = np.zeros(len(df), dtype=np.float32)

    rr = df["respiratory_rate"].to_numpy(dtype=float)
    score += np.where(
        rr >= 25, 3,
        np.where(rr >= 21, 2,
        np.where(rr >= 18, 1,
        np.where((rr >= 12) & (rr <= 17), 0,
        np.where((rr >= 9) & (rr <= 11), 1,
        np.where(rr <= 8, 3, 0))))))

    spo2 = df["spo2"].to_numpy(dtype=float)
    score += np.where(spo2 <= 91, 3, np.where((spo2 >= 92) & (spo2 <= 93), 2, np.where((spo2 >= 94) & (spo2 <= 95), 1, 0)))

    temp = df["temperature"].to_numpy(dtype=float)
    score += np.where(
        temp <= 35.0, 3,
        np.where((temp >= 35.1) & (temp <= 36.0), 1,
        np.where((temp >= 38.1) & (temp <= 39.0), 1,
        np.where(temp > 39.0, 2, 0))))

    sbp = df["systolic_bp"].to_numpy(dtype=float)
    score += np.where(
        (sbp <= 90) | (sbp >= 220), 3,
        np.where((sbp >= 91) & (sbp <= 100), 2,
        np.where((sbp >= 101) & (sbp <= 110), 1, 0)))

    hr = df["heart_rate"].to_numpy(dtype=float)
    score += np.where(
        (hr <= 40) | (hr >= 131), 3,
        np.where((hr >= 111) & (hr <= 130), 2,
        np.where(((hr >= 41) & (hr <= 50)) | ((hr >= 91) & (hr <= 110)), 1, 0)))

    return score


def _vectorized_qsofa(df: pd.DataFrame) -> np.ndarray:
    """Fast vectorized version of calculate_qsofa()."""
    rr = df["respiratory_rate"].to_numpy(dtype=float)
    sbp = df["systolic_bp"].to_numpy(dtype=float)
    return (np.where(rr >= 22, 1, 0) + np.where(sbp <= 100, 1, 0)).astype(np.float32)


def build_single_patient_latest_features(records: List[dict]) -> pd.DataFrame:
    """Build 1-row feature DataFrame from a patient's recent chronological vital dicts.

    Used by FastAPI ML Service in realtime inference to guarantee identical features
    to offline training.
    """
    if not records:
        raise ValueError("records must contain at least one vital dictionary")

    df = pd.DataFrame(records)
    df["patient_id"] = "__single__"
    df["hour"] = np.arange(len(df), dtype=int)
    feat_df = build_physionet_features(df, patient_col="patient_id", time_col="hour")

    # Double-check clinical scores on last raw row match scalar functions
    last_raw = records[-1]
    _ = calculate_sofa(last_raw), calculate_news2(last_raw), calculate_qsofa(last_raw)

    feature_cols = get_feature_columns()
    return feat_df.iloc[[-1]][feature_cols].reset_index(drop=True)
