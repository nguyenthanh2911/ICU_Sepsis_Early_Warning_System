from __future__ import annotations

import json
import os
import time
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Deque, Dict, List

import joblib
import mlflow
import numpy as np
import pandas as pd

from feature_engineering.clinical_scores import calculate_news2, calculate_sofa
from feature_engineering.physionet_features import (
    RAW_MODEL_COLS,
    build_single_patient_latest_features,
    get_feature_columns,
)
from ml.early_warning import EarlyWarningPredictor
from ml.explain import SepsisExplainer
from ml.mlflow_utils import load_production_model_with_metadata
from ml.models.xgboost_model import SepsisXGBModel

from .schemas import EarlyWarningResult, FeatureExplanation, PredictionResponse, VitalRequest


LEGACY_FEATURE_COLS = [
    "heart_rate", "systolic_bp", "diastolic_bp",
    "temperature", "spo2", "respiratory_rate",
    "lactate", "wbc", "creatinine", "bilirubin", "platelet",
]


@dataclass
class _LoadedArtifacts:
    model: Any | None
    preprocess_pipeline: Any | None
    explainer: SepsisExplainer | None
    feature_names: List[str]


class SepsisPredictor:
    _instance: "SepsisPredictor | None" = None

    def __init__(self) -> None:
        self.model_name = os.getenv("MODEL_NAME", "sepsis_xgboost_t6h")
        self.model_version = os.getenv("MODEL_VERSION", "unknown")
        self.model_auroc = float(os.getenv("MODEL_AUROC", "0.0"))
        self.model_auprc = 0.0
        self.model_utility = 0.0
        self.optimal_threshold = 0.55
        self.dataset = "PhysioNet/CinC Challenge 2019 (40,336 patients)"

        mlflow_uri = os.getenv("MLFLOW_URI") or os.getenv("MLFLOW_TRACKING_URI") or "http://localhost:5000"
        mlflow.set_tracking_uri(mlflow_uri)

        self._artifacts = self._load_artifacts()
        self._ew_predictor = EarlyWarningPredictor()
        self._patient_history: Dict[str, Deque[Dict[str, Any]]] = {}
        self._shap_cache: Dict[str, List[Dict[str, Any]]] = {}
        self._vitals_cache: Dict[str, Dict[str, Any]] = {}
        self._ew_cache: Dict[str, Dict[str, Any]] = {}

    @classmethod
    def get_instance(cls) -> "SepsisPredictor":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def _load_local_metadata(self) -> Dict[str, Any]:
        meta_path = Path(os.getenv("MODEL_METADATA_PATH", "artifacts/model_metadata_physionet.json"))
        if meta_path.exists():
            try:
                return json.loads(meta_path.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    def _detect_model_feature_names(self, model_obj: Any, fallback_names: List[str]) -> List[str]:
        try:
            booster = model_obj.get_booster() if hasattr(model_obj, "get_booster") else model_obj
            fnames = getattr(booster, "feature_names", None)
            if fnames and len(fnames) > 0:
                return list(fnames)
        except Exception:
            pass
        return fallback_names

    def _load_artifacts(self) -> _LoadedArtifacts:
        model_obj: Any | None = None
        explainer: SepsisExplainer | None = None
        preprocess_pipeline: Any | None = None
        local_meta = self._load_local_metadata()

        if local_meta:
            self.dataset = str(local_meta.get("dataset", self.dataset))
            if local_meta.get("test_auroc") is not None:
                self.model_auroc = float(local_meta["test_auroc"])
            if local_meta.get("test_auprc") is not None:
                self.model_auprc = float(local_meta["test_auprc"])
            if local_meta.get("test_utility") is not None:
                self.model_utility = float(local_meta["test_utility"])
            if local_meta.get("optimal_threshold") is not None:
                self.optimal_threshold = float(local_meta["optimal_threshold"])

        feature_names = get_feature_columns()

        try:
            model_obj, meta = load_production_model_with_metadata(self.model_name)
            if meta.get("model_version"):
                self.model_version = str(meta["model_version"])
            if meta.get("model_auroc") is not None:
                self.model_auroc = float(meta["model_auroc"])
            if meta.get("model_auprc") is not None:
                self.model_auprc = float(meta["model_auprc"])
            if meta.get("model_utility") is not None:
                self.model_utility = float(meta["model_utility"])
            if meta.get("optimal_threshold") is not None:
                self.optimal_threshold = float(meta["optimal_threshold"])

            feature_names = self._detect_model_feature_names(model_obj, feature_names)

            wrapped = SepsisXGBModel()
            wrapped.model = model_obj
            explainer = SepsisExplainer(wrapped)
        except Exception:
            model_obj = None
            explainer = None

        # Only needed if serving a legacy 11-feature model
        if len(feature_names) == len(LEGACY_FEATURE_COLS):
            try:
                preprocess_pipeline = joblib.load(
                    os.getenv("PREPROCESSOR_PATH", "artifacts/preprocessor_t6h.joblib")
                )
            except Exception:
                preprocess_pipeline = None

        return _LoadedArtifacts(
            model=model_obj,
            preprocess_pipeline=preprocess_pipeline,
            explainer=explainer,
            feature_names=feature_names,
        )

    def _predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        model = self._artifacts.model
        if model is None:
            return np.zeros((len(X), 2), dtype=float)

        if hasattr(model, "predict_proba"):
            return np.asarray(model.predict_proba(X))

        try:
            import xgboost as xgb

            dm = xgb.DMatrix(X)
            p1 = np.clip(np.asarray(model.predict(dm)).reshape(-1), 0.0, 1.0)
            return np.vstack([1.0 - p1, p1]).T
        except Exception as e:
            raise RuntimeError(f"Unsupported model type for predict_proba: {type(model)}") from e

    def _build_inference_row(self, patient_id: str, req: Dict[str, Any]) -> pd.DataFrame:
        hist = self._patient_history.setdefault(patient_id, deque(maxlen=24))
        raw_rec = {col: req.get(col) for col in RAW_MODEL_COLS}
        if raw_rec.get("map") is None and raw_rec.get("systolic_bp") and raw_rec.get("diastolic_bp"):
            raw_rec["map"] = (raw_rec["systolic_bp"] + 2.0 * raw_rec["diastolic_bp"]) / 3.0
        hist.append(raw_rec)

        fnames = self._artifacts.feature_names
        if len(fnames) == len(LEGACY_FEATURE_COLS) and fnames == LEGACY_FEATURE_COLS:
            X = pd.DataFrame([{col: req.get(col) for col in LEGACY_FEATURE_COLS}])
            for col in LEGACY_FEATURE_COLS:
                X[col] = pd.to_numeric(X[col], errors="coerce")
            if self._artifacts.preprocess_pipeline is not None:
                try:
                    X_p = self._artifacts.preprocess_pipeline.transform(X)
                    return pd.DataFrame(X_p, columns=LEGACY_FEATURE_COLS)
                except Exception:
                    pass
            return X

        feat_df = build_single_patient_latest_features(list(hist))
        # Guarantee exact column order expected by the registered XGBoost booster
        for col in fnames:
            if col not in feat_df.columns:
                feat_df[col] = np.nan
        return feat_df[fnames]

    def predict(self, vital_request: VitalRequest) -> PredictionResponse:
        req = vital_request.model_dump()
        patient_id = req["patient_id"]

        ts = req["timestamp"]
        if isinstance(ts, str):
            ts = datetime.fromisoformat(ts)

        # Build causal feature vector (also updates patient's 24h rolling buffer)
        X_df = self._build_inference_row(patient_id, req)

        # Latest forward-filled snapshot for clinical scores & dashboard display
        latest_merged = {col: (None if pd.isna(X_df[col].iloc[0]) else float(X_df[col].iloc[0]))
                         for col in RAW_MODEL_COLS if col in X_df.columns}
        sofa_score = calculate_sofa(latest_merged)
        news2_score = calculate_news2(latest_merged)

        # Inference
        start = time.perf_counter()
        proba = self._predict_proba(X_df)
        inference_time_ms = (time.perf_counter() - start) * 1000.0

        risk_score = float(proba[0, 1]) if proba.size else 0.0

        # Risk levels calibrated with PhysioNet optimal threshold
        critical_thr = max(0.65, min(0.75, self.optimal_threshold + 0.12))
        if risk_score < 0.30:
            risk_level = "LOW"
        elif risk_score < critical_thr:
            risk_level = "WARNING"
        else:
            risk_level = "CRITICAL"

        alert_triggered = risk_score >= critical_thr

        # SHAP explanation (top-5 features)
        top_features: List[FeatureExplanation] = []
        if self._artifacts.model is not None and self._artifacts.explainer is not None:
            try:
                exp = self._artifacts.explainer.explain(X_df, feature_names=list(X_df.columns))
                top_features = [FeatureExplanation(**d) for d in exp]
            except Exception:
                top_features = []

        self._shap_cache[patient_id] = [f.model_dump() for f in top_features]
        self._vitals_cache[patient_id] = {
            **latest_merged,
            "timestamp": ts.isoformat() if hasattr(ts, "isoformat") else str(ts),
        }

        ew_result = self._ew_predictor.predict_early_warning(
            patient_id=patient_id,
            current_vitals=latest_merged,
            risk_score_t6h=risk_score,
        )
        early_warning = EarlyWarningResult(**ew_result)
        self._ew_cache[patient_id] = ew_result

        return PredictionResponse(
            patient_id=patient_id,
            timestamp=ts,
            risk_score=risk_score,
            risk_level=risk_level,
            alert_triggered=alert_triggered,
            top_features=top_features,
            sofa_score=int(sofa_score),
            news2_score=int(news2_score),
            inference_time_ms=float(inference_time_ms),
            early_warning=early_warning,
        )

    def get_history(self, patient_id: str) -> Dict[str, Any]:
        return {
            "latest_vitals": self._vitals_cache.get(patient_id, {}),
            "top_features": self._shap_cache.get(patient_id, []),
            "early_warning": self._ew_cache.get(patient_id),
        }
