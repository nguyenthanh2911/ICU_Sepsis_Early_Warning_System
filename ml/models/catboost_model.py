from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import joblib
import numpy as np
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score


DEFAULT_CATBOOST_PARAMS: Dict[str, Any] = {
    "iterations":        1500,
    "learning_rate":     0.04,
    "depth":             6,
    "l2_leaf_reg":       6.0,
    "random_strength":   1.5,
    "subsample":         0.8,
    "eval_metric":       "AUC",
    "random_seed":       42,
    "thread_count":      -1,
    "verbose":           False,
    "allow_writing_files": False,
}


@dataclass
class SepsisCatBoostModel:
    params: Optional[Dict[str, Any]] = None
    model: Optional[CatBoostClassifier] = field(default=None, init=False)

    def __post_init__(self) -> None:
        merged = dict(DEFAULT_CATBOOST_PARAMS)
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
    ) -> "SepsisCatBoostModel":
        y_train_arr = np.asarray(y_train)
        params = dict(self.params or {})

        if sample_weight is None and "scale_pos_weight" not in params:
            neg = int((y_train_arr == 0).sum())
            pos = int((y_train_arr == 1).sum())
            params["scale_pos_weight"] = float(neg / max(pos, 1))
        elif sample_weight is not None and "scale_pos_weight" not in params:
            params["scale_pos_weight"] = 1.0

        early_stopping = int(params.pop("early_stopping_rounds", 60))
        self.model = CatBoostClassifier(**params)

        train_pool = Pool(X_train, label=y_train, weight=sample_weight)
        val_pool = Pool(X_val, label=y_val, weight=val_sample_weight)

        self.model.fit(
            train_pool,
            eval_set=val_pool,
            early_stopping_rounds=early_stopping,
            use_best_model=True,
            verbose=False,
        )

        best_it = self.model.get_best_iteration()
        try:
            train_auc = float(roc_auc_score(y_train_arr.astype(int), self.model.predict_proba(X_train)[:, 1]))
        except Exception:
            train_auc = float("nan")
        try:
            val_auc = float(roc_auc_score(np.asarray(y_val).astype(int), self.model.predict_proba(X_val)[:, 1]))
        except Exception:
            val_auc = float("nan")

        print(f"[CatBoost] best_iteration: {best_it} | train_AUC: {train_auc:.4f} | val_AUC: {val_auc:.4f}")
        self.params = params
        return self

    def predict_proba(self, X) -> np.ndarray:
        if self.model is None:
            raise ValueError("CatBoost model is not trained/loaded.")
        return np.asarray(self.model.predict_proba(X))

    def predict(self, X, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X)[:, 1] >= float(threshold)).astype(int)

    def save(self, path: str) -> None:
        if self.model is None:
            raise ValueError("CatBoost model is not trained/loaded.")
        joblib.dump({"model": self.model, "params": self.params}, path)

    @classmethod
    def load(cls, path: str) -> "SepsisCatBoostModel":
        payload = joblib.load(path)
        obj = cls(params=payload.get("params") if isinstance(payload, dict) else None)
        obj.model = payload["model"] if isinstance(payload, dict) and "model" in payload else payload
        return obj
