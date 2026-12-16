"""Shared feature engineering for PhysioNet Challenge 2019 (Training & Serving).

Using one canonical transformation ensures zero training-serving skew:
- 7 core vitals + 18 cross-hospital-balanced labs + 5 demographics (excludes ICULOS,
  EtCO2, BaseExcess, HCO3, Chloride to prevent truncation & hospital-ID shortcuts).
- Per-patient forward-fill ONLY (no backward-fill → zero future leakage).
- Preserves native NaN for unmeasured labs so GBDT models learn MNAR patterns directly.
- Adds causal MNAR measurement recency/frequency, clinical ratios (Shock Index, SpO2/FiO2,
  BUN/Creatinine), Sepsis-3 Delta-SOFA 24h, multi-horizon 6h/24h rolling statistics,
  patient baseline deviations, and key 12h/24h lab deltas.
"""
from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

# Canonical column names mapped from PhysioNet 2019 .psv files
PHYSIONET_TO_CANONICAL = {
    # 7 Core Vitals
    "HR": "heart_rate",
    "O2Sat": "spo2",
    "Temp": "temperature",
    "SBP": "systolic_bp",
    "MAP": "map",
    "DBP": "diastolic_bp",
    "Resp": "respiratory_rate",
    # 10 Core Labs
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
    # 8 Additional Balanced Labs (present in both training_setA & training_setB)
    "FiO2": "fio2",
    "pH": "ph",
    "PaCO2": "paco2",
    "Calcium": "calcium",
    "Magnesium": "magnesium",
    "Phosphate": "phosphate",
    "AST": "ast",
    "PTT": "ptt",
    # 5 Demographics & Admission Context (excludes ICULOS!)
    "Age": "age",
    "Gender": "gender",
    "HospAdmTime": "hosp_adm_time",
    "Unit1": "unit1",
    "Unit2": "unit2",
    # Label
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

CORE_LAB_COLS: List[str] = [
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

EXTRA_LAB_COLS: List[str] = [
    "fio2",
    "ph",
    "paco2",
    "calcium",
    "magnesium",
    "phosphate",
    "ast",
    "ptt",
]

LAB_COLS: List[str] = CORE_LAB_COLS + EXTRA_LAB_COLS

DEMO_COLS: List[str] = [
    "age",
    "gender",
    "hosp_adm_time",
    "unit1",
    "unit2",
]

RAW_MODEL_COLS: List[str] = VITAL_COLS + LAB_COLS + DEMO_COLS

ROLLING_VITALS: List[str] = [
    "heart_rate",
    "spo2",
    "temperature",
    "systolic_bp",
    "map",
    "respiratory_rate",
]

RECENCY_COLS: List[str] = [
    "lactate",
    "wbc",
    "creatinine",
    "platelet",
    "temperature",
]

LAB_DELTA_SPECS: List[tuple[str, int, str]] = [
    ("creatinine", 23, "creatinine_delta_24h"),
    ("wbc", 23, "wbc_delta_24h"),
    ("platelet", 23, "platelet_delta_24h"),
    ("bun", 23, "bun_delta_24h"),
    ("lactate", 11, "lactate_delta_12h"),
]


def get_feature_columns() -> List[str]:
    """Return deterministic ordered list of all 105 canonical causal model features."""
    cols = list(RAW_MODEL_COLS)
    # Clinical hemodynamic & organ ratios (6)
    cols.extend([
        "shock_index",
        "modified_shock_index",
        "pulse_pressure",
        "bun_creatinine_ratio",
        "spo2_fio2_ratio",
        "hr_temp_ratio",
    ])
    # Clinical severity scores + Sepsis-3 acute deltas (6)
    cols.extend([
        "sofa_score",
        "news2_score",
        "qsofa_score",
        "sofa_delta_6h",
        "sofa_delta_24h",
        "news2_delta_6h",
    ])
    # Multi-horizon 6h/24h rolling stats & patient baseline deviations (6 * 8 = 48)
    for v in ROLLING_VITALS:
        cols.extend([
            f"{v}_mean_6h",
            f"{v}_std_6h",
            f"{v}_delta_6h",
            f"{v}_mean_24h",
            f"{v}_min_24h",
            f"{v}_max_24h",
            f"{v}_delta_24h",
            f"{v}_dev_baseline",
        ])
    # Key lab acute deltas (5)
    cols.extend([name for _, _, name in LAB_DELTA_SPECS])
    # MNAR measurement indicators, recency & monitoring intensity (10)
    cols.extend([
        "lactate_measured",
        "bilirubin_measured",
        "labs_measured_count",
        "hours_since_last_lactate",
        "hours_since_last_wbc",
        "hours_since_last_creatinine",
        "hours_since_last_platelet",
        "hours_since_last_temperature",
        "vital_obs_count_6h",
        "lab_obs_count_24h",
    ])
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
    Strictly causal (past → current only) and preserves native NaN for GBDT MNAR learning.
    """
    out = df.copy()

    # Ensure all raw columns exist and are float32
    for col in RAW_MODEL_COLS:
        if col not in out.columns:
            out[col] = np.nan
        out[col] = pd.to_numeric(out[col], errors="coerce").astype(np.float32)

    has_pid = patient_col in out.columns
    if has_pid:
        sort_cols = [patient_col] + ([time_col] if time_col and time_col in out.columns else [])
        if len(sort_cols) > 1:
            out = out.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)

    # 1. MNAR measurement indicators, recency & clinician monitoring intensity BEFORE ffill
    row_vital_obs = out[VITAL_COLS].notna().sum(axis=1).astype(np.float32)
    row_lab_obs = out[LAB_COLS].notna().sum(axis=1).astype(np.float32)

    if has_pid:
        pid = out[patient_col]
        grp_raw = out.groupby(pid, sort=False, observed=True)
        pos = grp_raw.cumcount().astype(np.float32)

        out["lactate_measured"] = grp_raw["lactate"].transform(
            lambda s: s.notna().cummax().astype(np.float32)
        )
        out["bilirubin_measured"] = grp_raw["bilirubin"].transform(
            lambda s: s.notna().cummax().astype(np.float32)
        )

        # Causal hours since last actual measurement (NaN if never measured yet)
        for col in RECENCY_COLS:
            last_t = pos.where(out[col].notna()).groupby(pid, sort=False, observed=True).ffill()
            out[f"hours_since_last_{col}"] = (pos - last_t).astype(np.float32)

        out["vital_obs_count_6h"] = (
            row_vital_obs.groupby(pid, sort=False, observed=True)
            .rolling(window=6, min_periods=1)
            .sum()
            .reset_index(level=0, drop=True)
            .astype(np.float32)
        )
        out["lab_obs_count_24h"] = (
            row_lab_obs.groupby(pid, sort=False, observed=True)
            .rolling(window=24, min_periods=1)
            .sum()
            .reset_index(level=0, drop=True)
            .astype(np.float32)
        )
    else:
        pos = pd.Series(np.arange(len(out), dtype=np.float32), index=out.index)
        out["lactate_measured"] = out["lactate"].notna().cummax().astype(np.float32)
        out["bilirubin_measured"] = out["bilirubin"].notna().cummax().astype(np.float32)

        for col in RECENCY_COLS:
            last_t = pos.where(out[col].notna()).ffill()
            out[f"hours_since_last_{col}"] = (pos - last_t).astype(np.float32)

        out["vital_obs_count_6h"] = row_vital_obs.rolling(window=6, min_periods=1).sum().astype(np.float32)
        out["lab_obs_count_24h"] = row_lab_obs.rolling(window=24, min_periods=1).sum().astype(np.float32)

    # 2. Causal forward-fill per patient (strictly past → current, no backfill)
    if has_pid:
        pid = out[patient_col]
        out[VITAL_COLS] = out.groupby(pid, sort=False, observed=True)[VITAL_COLS].ffill(limit=vital_ffill_limit)
        out[LAB_COLS] = out.groupby(pid, sort=False, observed=True)[LAB_COLS].ffill(limit=lab_ffill_limit)
        out[DEMO_COLS] = out.groupby(pid, sort=False, observed=True)[DEMO_COLS].ffill()
    else:
        out[VITAL_COLS] = out[VITAL_COLS].ffill(limit=vital_ffill_limit)
        out[LAB_COLS] = out[LAB_COLS].ffill(limit=lab_ffill_limit)
        out[DEMO_COLS] = out[DEMO_COLS].ffill()

    # Count how many of the labs currently have valid recent values
    out["labs_measured_count"] = out[LAB_COLS].notna().sum(axis=1).astype(np.float32)

    # 3. Hemodynamic & organ-failure clinical ratios
    sbp_safe = out["systolic_bp"].where(out["systolic_bp"] > 10.0)
    map_safe = out["map"].where(out["map"] > 10.0)
    creat_safe = out["creatinine"].where(out["creatinine"] > 0.05)
    # PhysioNet FiO2 can be recorded as fraction (0.21-1.0) or percentage (21-100)
    fio2_raw = out["fio2"]
    fio2_frac = np.where(fio2_raw > 1.5, fio2_raw / 100.0, fio2_raw)
    fio2_safe = pd.Series(fio2_frac, index=out.index).where(lambda s: s > 0.15)
    temp_safe = out["temperature"].where(out["temperature"] > 25.0)

    out["shock_index"] = (out["heart_rate"] / sbp_safe).astype(np.float32)
    out["modified_shock_index"] = (out["heart_rate"] / map_safe).astype(np.float32)
    out["pulse_pressure"] = (out["systolic_bp"] - out["diastolic_bp"]).astype(np.float32)
    out["bun_creatinine_ratio"] = (out["bun"] / creat_safe).astype(np.float32)
    out["spo2_fio2_ratio"] = (out["spo2"] / fio2_safe).astype(np.float32)
    out["hr_temp_ratio"] = (out["heart_rate"] / temp_safe).astype(np.float32)

    # 4. Vectorized clinical scores + Sepsis-3 acute deltas (ΔSOFA 24h)
    out["sofa_score"] = _vectorized_sofa(out)
    out["news2_score"] = _vectorized_news2(out)
    out["qsofa_score"] = _vectorized_qsofa(out)

    if has_pid:
        g = out.groupby(out[patient_col], sort=False, observed=True)
        sofa_base_6 = g["sofa_score"].shift(5).fillna(g["sofa_score"].transform("first"))
        out["sofa_delta_6h"] = (out["sofa_score"] - sofa_base_6).astype(np.float32)

        sofa_min_24 = g["sofa_score"].rolling(window=24, min_periods=1).min().reset_index(level=0, drop=True)
        out["sofa_delta_24h"] = (out["sofa_score"] - sofa_min_24).astype(np.float32)

        news2_base_6 = g["news2_score"].shift(5).fillna(g["news2_score"].transform("first"))
        out["news2_delta_6h"] = (out["news2_score"] - news2_base_6).astype(np.float32)
    else:
        first_sofa = out["sofa_score"].iloc[0] if len(out) else np.nan
        first_news2 = out["news2_score"].iloc[0] if len(out) else np.nan
        out["sofa_delta_6h"] = (out["sofa_score"] - out["sofa_score"].shift(5).fillna(first_sofa)).astype(np.float32)
        out["sofa_delta_24h"] = (out["sofa_score"] - out["sofa_score"].rolling(window=24, min_periods=1).min()).astype(np.float32)
        out["news2_delta_6h"] = (out["news2_score"] - out["news2_score"].shift(5).fillna(first_news2)).astype(np.float32)

    # 5. Multi-horizon 6h & 24h causal rolling statistics + patient baseline deviations
    new_cols: dict[str, pd.Series] = {}
    if has_pid:
        pid = out[patient_col]
        g = out.groupby(pid, sort=False, observed=True)
        for v in ROLLING_VITALS:
            roll6 = g[v].rolling(window=6, min_periods=1)
            new_cols[f"{v}_mean_6h"] = roll6.mean().reset_index(level=0, drop=True).astype(np.float32)
            new_cols[f"{v}_std_6h"] = roll6.std(ddof=0).reset_index(level=0, drop=True).fillna(0.0).astype(np.float32)
            first_v = g[v].transform("first")
            base_6 = g[v].shift(5).fillna(first_v)
            new_cols[f"{v}_delta_6h"] = (out[v] - base_6).astype(np.float32)

            roll24 = g[v].rolling(window=24, min_periods=1)
            new_cols[f"{v}_mean_24h"] = roll24.mean().reset_index(level=0, drop=True).astype(np.float32)
            new_cols[f"{v}_min_24h"] = roll24.min().reset_index(level=0, drop=True).astype(np.float32)
            new_cols[f"{v}_max_24h"] = roll24.max().reset_index(level=0, drop=True).astype(np.float32)
            base_24 = g[v].shift(23).fillna(first_v)
            new_cols[f"{v}_delta_24h"] = (out[v] - base_24).astype(np.float32)

            # Fast vectorized causal expanding mean (patient personal baseline)
            val_zero = out[v].fillna(0.0).astype(np.float64)
            cnt_one = out[v].notna().astype(np.float64)
            cum_sum = val_zero.groupby(pid, sort=False, observed=True).cumsum()
            cum_cnt = cnt_one.groupby(pid, sort=False, observed=True).cumsum().replace(0.0, np.nan)
            exp_mean = cum_sum / cum_cnt
            new_cols[f"{v}_dev_baseline"] = (out[v] - exp_mean).astype(np.float32)

        for lab_col, lag, delta_name in LAB_DELTA_SPECS:
            new_cols[delta_name] = (out[lab_col] - g[lab_col].shift(lag)).astype(np.float32)
    else:
        for v in ROLLING_VITALS:
            roll6 = out[v].rolling(window=6, min_periods=1)
            new_cols[f"{v}_mean_6h"] = roll6.mean().astype(np.float32)
            new_cols[f"{v}_std_6h"] = roll6.std(ddof=0).fillna(0.0).astype(np.float32)
            first_v = out[v].dropna().iloc[0] if out[v].notna().any() else np.nan
            base_6 = out[v].shift(5).fillna(first_v)
            new_cols[f"{v}_delta_6h"] = (out[v] - base_6).astype(np.float32)

            roll24 = out[v].rolling(window=24, min_periods=1)
            new_cols[f"{v}_mean_24h"] = roll24.mean().astype(np.float32)
            new_cols[f"{v}_min_24h"] = roll24.min().astype(np.float32)
            new_cols[f"{v}_max_24h"] = roll24.max().astype(np.float32)
            base_24 = out[v].shift(23).fillna(first_v)
            new_cols[f"{v}_delta_24h"] = (out[v] - base_24).astype(np.float32)

            exp_mean = out[v].expanding(min_periods=1).mean()
            new_cols[f"{v}_dev_baseline"] = (out[v] - exp_mean).astype(np.float32)

        for lab_col, lag, delta_name in LAB_DELTA_SPECS:
            new_cols[delta_name] = (out[lab_col] - out[lab_col].shift(lag)).astype(np.float32)

    out = pd.concat([out, pd.DataFrame(new_cols, index=out.index)], axis=1)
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

    feature_cols = get_feature_columns()
    return feat_df.iloc[[-1]][feature_cols].reset_index(drop=True)
