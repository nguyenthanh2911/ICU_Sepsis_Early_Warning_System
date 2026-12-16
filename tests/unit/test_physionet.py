"""Unit tests for PhysioNet 2019 feature engineering, Utility Score, and synthetic augmentation."""
from __future__ import annotations

import numpy as np
import pandas as pd

from data_pipeline.data_generator import augment_sepsis_patients
from feature_engineering.physionet_features import (
    build_physionet_features,
    build_single_patient_latest_features,
    get_feature_columns,
)
from ml.evaluate import compute_physionet_utility


def _sample_physionet_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "patient_id": "P001", "hour": 0,
                "heart_rate": 80.0, "spo2": 98.0, "temperature": 37.0,
                "systolic_bp": 120.0, "map": 85.0, "diastolic_bp": 70.0, "respiratory_rate": 16.0,
                "lactate": np.nan, "wbc": 8.5, "creatinine": 0.9, "bilirubin": np.nan, "platelet": 220.0,
                "bun": 14.0, "glucose": 110.0, "potassium": 4.0, "hgb": 13.0, "hct": 39.0,
                "age": 65.0, "gender": 1.0, "sepsis_label": 0,
            },
            {
                "patient_id": "P001", "hour": 1,
                "heart_rate": 95.0, "spo2": 96.0, "temperature": np.nan,
                "systolic_bp": 105.0, "map": 75.0, "diastolic_bp": np.nan, "respiratory_rate": 20.0,
                "lactate": 2.8, "wbc": np.nan, "creatinine": np.nan, "bilirubin": np.nan, "platelet": np.nan,
                "bun": np.nan, "glucose": np.nan, "potassium": np.nan, "hgb": np.nan, "hct": np.nan,
                "age": 65.0, "gender": 1.0, "sepsis_label": 1,
            },
            {
                "patient_id": "P002", "hour": 0,
                "heart_rate": 72.0, "spo2": 99.0, "temperature": 36.8,
                "systolic_bp": 125.0, "map": 90.0, "diastolic_bp": 75.0, "respiratory_rate": 14.0,
                "lactate": np.nan, "wbc": 7.0, "creatinine": 0.8, "bilirubin": np.nan, "platelet": 250.0,
                "bun": 12.0, "glucose": 98.0, "potassium": 4.1, "hgb": 13.5, "hct": 40.0,
                "age": 50.0, "gender": 0.0, "sepsis_label": 0,
            },
        ]
    )


class TestPhysioNetFeatures:
    def test_feature_count_and_no_shortcut_cols(self):
        cols = get_feature_columns()
        assert len(cols) == 45
        assert "ICULOS" not in cols and "iculos" not in cols
        assert "EtCO2" not in cols and "etco2" not in cols

    def test_causal_ffill_and_mnar_preserved(self):
        df = _sample_physionet_df()
        feat = build_physionet_features(df, patient_col="patient_id", time_col="hour")

        p1 = feat[feat["patient_id"] == "P001"].reset_index(drop=True)
        # Hour 0: lactate was NaN → lactate_measured must be 0 (no future leakage!)
        assert p1.loc[0, "lactate_measured"] == 0.0
        assert pd.isna(p1.loc[0, "lactate"])
        # Hour 1: lactate measured → 1.0; temperature forward-filled from hour 0 (37.0)
        assert p1.loc[1, "lactate_measured"] == 1.0
        assert p1.loc[1, "temperature"] == 37.0
        # Unmeasured bilirubin stays NaN for XGBoost native handling
        assert pd.isna(p1.loc[1, "bilirubin"])
        # Heart rate delta_6h = 95 - 80 = +15
        assert np.isclose(p1.loc[1, "heart_rate_delta_6h"], 15.0)

    def test_zero_training_serving_skew(self):
        df = _sample_physionet_df()
        batch_feat = build_physionet_features(df, patient_col="patient_id", time_col="hour")
        p1_batch_last = batch_feat[batch_feat["patient_id"] == "P001"].iloc[-1][get_feature_columns()]

        p1_recs = df[df["patient_id"] == "P001"].to_dict("records")
        single_row = build_single_patient_latest_features(p1_recs).iloc[0]

        for col in get_feature_columns():
            a, b = p1_batch_last[col], single_row[col]
            if pd.isna(a) and pd.isna(b):
                continue
            assert np.isclose(float(a), float(b), atol=1e-5), f"Mismatch in {col}: {a} vs {b}"


class TestPhysioNetUtilityScore:
    def test_perfect_prediction_is_one(self):
        pids = ["P1"] * 12 + ["P2"] * 10
        y_true = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1] + [0] * 10
        # Optimal prediction predicts 1 from dt=-12..+3 (all hours here for P1) and 0 for P2
        y_pred = [1] * 12 + [0] * 10
        u = compute_physionet_utility(pids, y_true, y_pred)
        assert np.isclose(u, 1.0, atol=1e-6)

    def test_inaction_is_zero(self):
        pids = ["P1"] * 12 + ["P2"] * 10
        y_true = [0] * 6 + [1] * 6 + [0] * 10
        y_pred = [0] * 22
        u = compute_physionet_utility(pids, y_true, y_pred)
        assert np.isclose(u, 0.0, atol=1e-6)

    def test_false_alarms_reduce_utility(self):
        pids = ["P1"] * 12 + ["P2"] * 10
        y_true = [0] * 6 + [1] * 6 + [0] * 10
        y_pred = [0] * 12 + [1] * 10
        u = compute_physionet_utility(pids, y_true, y_pred)
        assert u < 0.0


class TestSyntheticAugmentation:
    def test_augments_only_sepsis_patients_and_preserves_missingness(self):
        df = _sample_physionet_df()
        aug = augment_sepsis_patients(df, multiplier=2, noise_scale=0.04, random_seed=42)

        # P001 (sepsis, 2 rows) duplicated 2x → +4 rows; P002 (non-sepsis) not duplicated
        assert len(aug) == len(df) + 4
        syn_rows = aug[aug["patient_id"].astype(str).str.startswith("SYN")]
        assert syn_rows["patient_id"].nunique() == 2
        # Bilirubin was NaN for P001 → must remain NaN in synthetic copies
        assert syn_rows["bilirubin"].isna().all()
