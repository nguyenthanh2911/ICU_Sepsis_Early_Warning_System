"""Unit tests for PhysioNet 2019 105-feature engineering, Utility Score, sample weighting, GBDT models & Ensemble TreeSHAP."""
from __future__ import annotations

import numpy as np
import pandas as pd

from data_pipeline.data_generator import augment_sepsis_patients
from feature_engineering.physionet_features import (
    build_physionet_features,
    build_single_patient_latest_features,
    get_feature_columns,
)
from ml.evaluate import (
    apply_temporal_ema,
    compute_physionet_utility,
    compute_utility_sample_weights,
)
from ml.explain import SepsisExplainer
from ml.models.catboost_model import SepsisCatBoostModel
from ml.models.ensemble_model import SepsisEnsembleModel
from ml.models.lightgbm_model import SepsisLGBMModel
from ml.models.xgboost_model import SepsisXGBModel


def _sample_physionet_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "patient_id": "P001", "hour": 0,
                "heart_rate": 80.0, "spo2": 98.0, "temperature": 37.0,
                "systolic_bp": 120.0, "map": 85.0, "diastolic_bp": 70.0, "respiratory_rate": 16.0,
                "lactate": np.nan, "wbc": 8.5, "creatinine": 0.9, "bilirubin": np.nan, "platelet": 220.0,
                "bun": 14.0, "glucose": 110.0, "potassium": 4.0, "hgb": 13.0, "hct": 39.0,
                "fio2": 0.21, "ph": np.nan, "paco2": np.nan, "calcium": 8.8,
                "magnesium": 2.0, "phosphate": 3.5, "ast": np.nan, "ptt": np.nan,
                "age": 65.0, "gender": 1.0, "hosp_adm_time": -4.5, "unit1": 1.0, "unit2": 0.0,
                "sepsis_label": 0,
            },
            {
                "patient_id": "P001", "hour": 1,
                "heart_rate": 95.0, "spo2": 96.0, "temperature": np.nan,
                "systolic_bp": 105.0, "map": 75.0, "diastolic_bp": np.nan, "respiratory_rate": 20.0,
                "lactate": 2.8, "wbc": np.nan, "creatinine": np.nan, "bilirubin": np.nan, "platelet": np.nan,
                "bun": np.nan, "glucose": np.nan, "potassium": np.nan, "hgb": np.nan, "hct": np.nan,
                "fio2": np.nan, "ph": 7.34, "paco2": 40.0, "calcium": np.nan,
                "magnesium": np.nan, "phosphate": np.nan, "ast": np.nan, "ptt": np.nan,
                "age": 65.0, "gender": 1.0, "hosp_adm_time": -4.5, "unit1": 1.0, "unit2": 0.0,
                "sepsis_label": 1,
            },
            {
                "patient_id": "P002", "hour": 0,
                "heart_rate": 72.0, "spo2": 99.0, "temperature": 36.8,
                "systolic_bp": 125.0, "map": 90.0, "diastolic_bp": 75.0, "respiratory_rate": 14.0,
                "lactate": np.nan, "wbc": 7.0, "creatinine": 0.8, "bilirubin": np.nan, "platelet": 250.0,
                "bun": 12.0, "glucose": 98.0, "potassium": 4.1, "hgb": 13.5, "hct": 40.0,
                "fio2": np.nan, "ph": np.nan, "paco2": np.nan, "calcium": np.nan,
                "magnesium": np.nan, "phosphate": np.nan, "ast": np.nan, "ptt": np.nan,
                "age": 50.0, "gender": 0.0, "hosp_adm_time": -0.5, "unit1": 0.0, "unit2": 1.0,
                "sepsis_label": 0,
            },
        ]
    )


class TestPhysioNetFeatures:
    def test_feature_count_and_no_shortcut_cols(self):
        cols = get_feature_columns()
        assert len(cols) == 105
        for forbidden in ("ICULOS", "iculos", "EtCO2", "etco2", "BaseExcess", "HCO3", "Chloride"):
            assert forbidden not in cols
        assert "hosp_adm_time" in cols
        assert "sofa_delta_24h" in cols
        assert "hours_since_last_lactate" in cols
        assert "heart_rate_dev_baseline" in cols

    def test_causal_ffill_recency_and_mnar_preserved(self):
        df = _sample_physionet_df()
        feat = build_physionet_features(df, patient_col="patient_id", time_col="hour")

        p1 = feat[feat["patient_id"] == "P001"].reset_index(drop=True)
        # Hour 0: lactate was NaN → lactate_measured=0, hours_since_last_lactate=NaN
        assert p1.loc[0, "lactate_measured"] == 0.0
        assert pd.isna(p1.loc[0, "lactate"])
        assert pd.isna(p1.loc[0, "hours_since_last_lactate"])
        assert p1.loc[0, "hours_since_last_wbc"] == 0.0

        # Hour 1: lactate measured → 1.0 & hours_since_last_lactate=0; wbc was measured 1h ago → 1.0
        assert p1.loc[1, "lactate_measured"] == 1.0
        assert p1.loc[1, "hours_since_last_lactate"] == 0.0
        assert p1.loc[1, "hours_since_last_wbc"] == 1.0
        assert p1.loc[1, "temperature"] == 37.0
        assert p1.loc[1, "hours_since_last_temperature"] == 1.0
        # Unmeasured bilirubin stays NaN for native GBDT handling
        assert pd.isna(p1.loc[1, "bilirubin"])
        # Heart rate delta_6h = 95 - 80 = +15; expanding mean = (80+95)/2 = 87.5 → dev_baseline = +7.5
        assert np.isclose(p1.loc[1, "heart_rate_delta_6h"], 15.0)
        assert np.isclose(p1.loc[1, "heart_rate_dev_baseline"], 7.5)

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

    def test_utility_sample_weights_and_ema(self):
        # P1 has first SepsisLabel=1 at hour 10 → t_sepsis=16
        # dt = t - 16: hours 4..9 are [-12..-7], hours 10..16 are [-6..0], hours 17..19 are [1..3], hour 20 is +4
        pids = ["P1"] * 21 + ["P2"] * 5
        y_true = [0] * 10 + [1] * 11 + [0] * 5
        w = compute_utility_sample_weights(pids, y_true)
        assert np.isclose(w[0], 1.0)    # far before onset
        assert np.isclose(w[6], 0.2)    # pre-onset [-12, -7]
        assert np.isclose(w[10], 10.0)  # peak early detection [-6, 0]
        assert np.isclose(w[18], 4.0)   # late window (0, +3]
        assert np.isclose(w[20], 0.5)   # post-window > +3
        assert np.isclose(w[22], 1.0)   # non-sepsis patient

        probs = np.array([0.1, 0.5, 0.9, 0.2, 0.8])
        ema = apply_temporal_ema(["A", "A", "A", "B", "B"], probs, alpha=0.5)
        assert np.isclose(ema[0], 0.1)
        assert np.isclose(ema[1], 0.3)
        assert np.isclose(ema[2], 0.6)
        # New patient B resets EMA state
        assert np.isclose(ema[3], 0.2)
        assert np.isclose(ema[4], 0.5)


class TestMultiModelGBDTAndEnsembleSHAP:
    def test_xgb_lgbm_catboost_ensemble_and_weighted_shap(self):
        rng = np.random.default_rng(42)
        n = 160
        cols = ["f1", "f2", "f3", "f4"]
        X = pd.DataFrame(rng.normal(size=(n, 4)), columns=cols)
        # Inject NaNs to verify native missingness support across all 3 models
        X.loc[rng.random(n) < 0.2, "f2"] = np.nan
        y = ((X["f1"] + 0.5 * X["f3"] + rng.normal(scale=0.5, size=n)) > 0.8).astype(int)
        X_tr, y_tr = X.iloc[:120], y.iloc[:120]
        X_va, y_va = X.iloc[120:], y.iloc[120:]

        xgb_m = SepsisXGBModel(params={"n_estimators": 20, "max_depth": 3, "min_child_weight": 2}).fit(X_tr, y_tr, X_va, y_va)
        lgb_m = SepsisLGBMModel(params={"n_estimators": 20, "num_leaves": 7, "min_child_samples": 5}).fit(X_tr, y_tr, X_va, y_va)
        cat_m = SepsisCatBoostModel(params={"iterations": 20, "depth": 3}).fit(X_tr, y_tr, X_va, y_va)

        ens = SepsisEnsembleModel(
            models={"xgboost": xgb_m, "lightgbm": lgb_m, "catboost": cat_m},
            weights={"xgboost": 0.4, "lightgbm": 0.35, "catboost": 0.25},
            feature_names=cols,
        )
        proba = ens.predict_proba(X_va)
        assert proba.shape == (len(X_va), 2)
        assert np.all((proba >= 0.0) & (proba <= 1.0))

        # Exact weighted TreeSHAP across all 3 tree models
        explainer = SepsisExplainer(ens)
        top = explainer.explain(X_va.iloc[[0]], feature_names=cols, top_k=4)
        assert len(top) == 4
        assert all("feature" in item and np.isfinite(item["shap_value"]) for item in top)


class TestSyntheticAugmentation:
    def test_augments_only_sepsis_patients_and_preserves_missingness(self):
        df = _sample_physionet_df()
        aug = augment_sepsis_patients(df, multiplier=2, noise_scale=0.04, random_seed=42)

        assert len(aug) == len(df) + 4
        syn_rows = aug[aug["patient_id"].astype(str).str.startswith("SYN")]
        assert syn_rows["patient_id"].nunique() == 2
        assert syn_rows["bilirubin"].isna().all()
