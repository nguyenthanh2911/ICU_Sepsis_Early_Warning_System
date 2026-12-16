from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
import shap

from .models.ensemble_model import SepsisEnsembleModel


def _extract_positive_shap_row(shap_vals: Any) -> np.ndarray:
    """Normalize TreeExplainer output across XGBoost, LightGBM, CatBoost, and SHAP versions."""
    if isinstance(shap_vals, list):
        arr = np.asarray(shap_vals[1] if len(shap_vals) > 1 else shap_vals[0])
    else:
        arr = np.asarray(shap_vals)

    if arr.ndim == 3:
        # Shape (n_samples, n_features, 2) → positive class slice
        return arr[0, :, 1] if arr.shape[2] >= 2 else arr[0, :, 0]
    if arr.ndim == 2:
        return arr[0]
    return arr.reshape(-1)


class SepsisExplainer:
    """Unified exact TreeSHAP explainer for XGBoost, LightGBM, CatBoost, and Weighted GBDT Ensembles."""

    def __init__(self, model: Any):
        raw = getattr(model, "model", model)
        if raw is None:
            raise ValueError("Model is not trained/loaded.")
        self.model = model
        self._is_ensemble = isinstance(raw, SepsisEnsembleModel)

        if self._is_ensemble:
            self._member_explainers: List[Tuple[str, float, shap.TreeExplainer]] = []
            for name, est in raw.models.items():
                w = float(raw.weights.get(name, 0.0))
                if w > 0.0:
                    self._member_explainers.append((name, w, shap.TreeExplainer(est)))
            self._explainer = None
        else:
            self._member_explainers = []
            self._explainer = shap.TreeExplainer(raw)

    def explain(self, X_instance, feature_names, top_k: int = 5) -> List[Dict[str, Any]]:
        if isinstance(X_instance, pd.Series):
            x_df = X_instance.to_frame().T
        elif isinstance(X_instance, pd.DataFrame):
            x_df = X_instance
        else:
            arr = np.asarray(X_instance).reshape(1, -1)
            x_df = pd.DataFrame(arr, columns=list(feature_names))

        if self._is_ensemble:
            combined = np.zeros(x_df.shape[1], dtype=np.float64)
            total_w = 0.0
            for _name, w, exp in self._member_explainers:
                vals = _extract_positive_shap_row(exp.shap_values(x_df))
                combined += w * vals.astype(np.float64)
                total_w += w
            values = combined / total_w if total_w > 0 else combined
        else:
            values = _extract_positive_shap_row(self._explainer.shap_values(x_df))

        feats = list(x_df.columns)
        pairs = list(zip(feats, values))
        pairs.sort(key=lambda t: abs(float(t[1])), reverse=True)

        return [{"feature": f, "shap_value": float(v)} for f, v in pairs[:top_k]]
