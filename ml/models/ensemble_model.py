"""Weighted GBDT Ensemble (XGBoost + LightGBM + CatBoost) with MLflow PyFunc packaging."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import joblib
import mlflow.pyfunc
import numpy as np
import pandas as pd


class SepsisEnsembleModel:
    """Weighted probability ensemble combining trained GBDT models.

    Compatible with `SepsisExplainer` for exact weighted TreeSHAP in realtime serving.
    """

    def __init__(
        self,
        models: Dict[str, Any],
        weights: Dict[str, float],
        feature_names: Optional[List[str]] = None,
        model_type: str = "ensemble_xgb_lgbm_cat",
    ) -> None:
        if not models:
            raise ValueError("models dict must not be empty")
        self.models: Dict[str, Any] = {k: getattr(v, "model", v) for k, v in models.items()}

        total_w = float(sum(max(0.0, float(weights.get(k, 0.0))) for k in self.models))
        if total_w <= 0:
            eq = 1.0 / len(self.models)
            self.weights: Dict[str, float] = {k: eq for k in self.models}
        else:
            self.weights = {k: max(0.0, float(weights.get(k, 0.0))) / total_w for k in self.models}

        self.feature_names: List[str] = list(feature_names) if feature_names else []
        self.model_type = model_type

    def predict_proba(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        if isinstance(X, pd.DataFrame) and self.feature_names:
            X_in = X[self.feature_names]
        else:
            X_in = X

        p1_total = np.zeros(len(X_in), dtype=np.float64)
        for name, est in self.models.items():
            w = self.weights.get(name, 0.0)
            if w <= 0.0:
                continue
            proba = np.asarray(est.predict_proba(X_in))
            p1 = proba[:, 1] if proba.ndim == 2 and proba.shape[1] >= 2 else proba.reshape(-1)
            p1_total += w * p1

        p1_clipped = np.clip(p1_total, 0.0, 1.0)
        return np.vstack([1.0 - p1_clipped, p1_clipped]).T

    def predict(self, X: pd.DataFrame | np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= float(threshold)).astype(int)

    def save(self, path: str) -> None:
        joblib.dump(self, path)

    @classmethod
    def load(cls, path: str) -> "SepsisEnsembleModel":
        obj = joblib.load(path)
        if not isinstance(obj, cls):
            raise TypeError(f"Expected SepsisEnsembleModel, got {type(obj)}")
        return obj


class SepsisMLflowPyFunc(mlflow.pyfunc.PythonModel):
    """Unified MLflow PythonModel wrapper supporting XGBoost, LightGBM, CatBoost, and Ensembles."""

    def load_context(self, context) -> None:
        bundle = joblib.load(context.artifacts["model_bundle"])
        self.estimator = bundle["estimator"]
        self.feature_names: List[str] = list(bundle.get("feature_names") or [])
        self.model_type: str = str(bundle.get("model_type", "unknown"))

    def predict(self, context, model_input: pd.DataFrame) -> np.ndarray:
        _ = context
        X = model_input[self.feature_names] if self.feature_names and isinstance(model_input, pd.DataFrame) else model_input
        proba = np.asarray(self.estimator.predict_proba(X))
        return proba[:, 1] if proba.ndim == 2 and proba.shape[1] >= 2 else proba.reshape(-1)
