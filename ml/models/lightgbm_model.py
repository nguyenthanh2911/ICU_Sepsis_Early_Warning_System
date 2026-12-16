from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import joblib
import lightgbm as lgb
import numpy as np
from sklearn.metrics import roc_auc_score


DEFAULT_LGBM_PARAMS: Dict[str, Any] = {
    "n_estimators":      1500,
    "learning_rate":     0.03,
    "num_leaves":        63,
    "max_depth":         7,
    "min_child_samples": 100,
    "subsample":         0.8,
    "subsample_freq":    1,
    "colsample_bytree":  0.7,
    "reg_alpha":         2.0,
    "reg_lambda":        5.0,
    "n_jobs":            -1,
    "random_state":      42,
    "verbose":           -1,
}


@dataclass
class SepsisLGBMModel:
    params: Optional[Dict[str, Any]] = None
    model: Optional[lgb.LGBMClassifier] = field(default=None, init=False)

    def __post_init__(self) -> None:
        merged = dict(DEFAULT_LGBM_PARAMS)
        if self.params:
            merged.update(self.params)
        self.params = merged

    def fit(
        self,
        X_train,
        y_train,
        X_val,
        y_val,
        sample_weight: Optional[np.ndarray] = None,
        val_sample_weight: Optional[np.ndarray] = None,
    ) -> "SepsisLGBMModel":
        y_train_arr = np.asarray(y_train)
        params = dict(self.params or {})

        if sample_weight is None and "scale_pos_weight" not in params:
            neg = int((y_train_arr == 0).sum())
            pos = int((y_train_arr == 1).sum())
            params["scale_pos_weight"] = float(neg / max(pos, 1))
        elif sample_weight is not None and "scale_pos_weight" not in params:
            params["scale_pos_weight"] = 1.0

        early_stopping = int(params.pop("early_stopping_rounds", 60))
        self.model = lgb.LGBMClassifier(**params)

        fit_kwargs: Dict[str, Any] = {
            "eval_set": [(X_val, y_val)],
            "eval_metric": ["auc", "average_precision"],
            "callbacks": [lgb.early_stopping(stopping_rounds=early_stopping, verbose=False)],
        }
        if sample_weight is not None:
            fit_kwargs["sample_weight"] = sample_weight
        if val_sample_weight is not None:
            fit_kwargs["eval_sample_weight"] = [val_sample_weight]

        self.model.fit(X_train, y_train, **fit_kwargs)

        best_it = getattr(self.model, "best_iteration_", None)
        try:
            train_auc = float(roc_auc_score(y_train_arr.astype(int), self.model.predict_proba(X_train)[:, 1]))
        except Exception:
            train_auc = float("nan")
        try:
            val_auc = float(roc_auc_score(np.asarray(y_val).astype(int), self.model.predict_proba(X_val)[:, 1]))
        except Exception:
            val_auc = float("nan")

        print(f"[LightGBM] best_iteration: {best_it} | train_AUC: {train_auc:.4f} | val_AUC: {val_auc:.4f}")
        self.params = params
        return self

    def predict_proba(self, X) -> np.ndarray:
        if self.model is None:
            raise ValueError("LightGBM model is not trained/loaded.")
        return np.asarray(self.model.predict_proba(X))

    def predict(self, X, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= float(threshold)).astype(int)

    def save(self, path: str) -> None:
        if self.model is None:
            raise ValueError("LightGBM model is not trained/loaded.")
        joblib.dump({"model": self.model, "params": self.params}, path)

    @classmethod
    def load(cls, path: str) -> "SepsisLGBMModel":
        payload = joblib.load(path)
        obj = cls(params=payload.get("params") if isinstance(payload, dict) else None)
        obj.model = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
        return obj
