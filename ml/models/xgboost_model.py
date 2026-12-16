from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import joblib
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier


DEFAULT_PARAMS: Dict[str, Any] = {
    "n_estimators":     1200,
    "max_depth":        6,
    "learning_rate":    0.03,
    "subsample":        0.8,
    "colsample_bytree": 0.7,
    "colsample_bylevel": 0.8,
    "min_child_weight": 50,
    "gamma":            1.0,
    "reg_alpha":        2.0,
    "reg_lambda":       5.0,
    "max_delta_step":   1,
    "tree_method":      "hist",
    "n_jobs":           -1,
    "eval_metric":      ["auc", "aucpr"],
    "random_state":     42,
}


@dataclass
class SepsisXGBModel:
    params: Optional[Dict[str, Any]] = None
    model: Optional[XGBClassifier] = field(default=None, init=False)

    def __post_init__(self) -> None:
        if self.params is None:
            self.params = dict(DEFAULT_PARAMS)
        else:
            merged = dict(DEFAULT_PARAMS)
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
    ) -> "SepsisXGBModel":
        y_train_arr = np.asarray(y_train)
        params = dict(self.params or {})

        # Only auto-compute raw scale_pos_weight if caller didn't pass custom sample_weight or explicit scale_pos_weight
        if sample_weight is None and "scale_pos_weight" not in params:
            neg = int((y_train_arr == 0).sum())
            pos = int((y_train_arr == 1).sum())
            params["scale_pos_weight"] = float(neg / max(pos, 1))
        elif sample_weight is not None and "scale_pos_weight" not in params:
            params["scale_pos_weight"] = 1.0

        early_stopping = int(params.pop("early_stopping_rounds", 50))
        fit_kwargs: Dict[str, Any] = {
            "eval_set": [(X_val, y_val)],
            "verbose": False,
        }
        if sample_weight is not None:
            fit_kwargs["sample_weight"] = sample_weight
        if val_sample_weight is not None:
            fit_kwargs["sample_weight_eval_set"] = [val_sample_weight]

        self.model = XGBClassifier(early_stopping_rounds=early_stopping, **params)
        self.model.fit(X_train, y_train, **fit_kwargs)

        best_it = getattr(self.model, "best_iteration", None)
        try:
            train_auc = float(roc_auc_score(y_train_arr.astype(int), self.model.predict_proba(X_train)[:, 1]))
        except Exception:
            train_auc = float("nan")
        try:
            val_auc = float(roc_auc_score(np.asarray(y_val).astype(int), self.model.predict_proba(X_val)[:, 1]))
        except Exception:
            val_auc = float("nan")

        print(f"[XGBoost] best_iteration: {best_it} | train_AUC: {train_auc:.4f} | val_AUC: {val_auc:.4f}")
        if np.isfinite(train_auc) and np.isfinite(val_auc) and (train_auc - val_auc) > 0.15:
            print("POSSIBLE OVERFIT DETECTED")

        self.params = params
        return self

    def cross_validate(self, X, y, n_folds: int = 5) -> Dict[str, float]:
        skf = StratifiedKFold(n_splits=int(n_folds), shuffle=True, random_state=42)

        aucs: list[float] = []
        f1s: list[float] = []

        y_arr = np.asarray(y).astype(int)
        for train_idx, val_idx in skf.split(X, y_arr):
            X_tr = X.iloc[train_idx] if hasattr(X, "iloc") else X[train_idx]
            y_tr = y_arr[train_idx]
            X_va = X.iloc[val_idx] if hasattr(X, "iloc") else X[val_idx]
            y_va = y_arr[val_idx]

            fold_model = SepsisXGBModel(params=dict(self.params or {}))
            fold_model.fit(X_tr, y_tr, X_va, y_va)

            y_proba = np.asarray(fold_model.predict_proba(X_va))[:, 1]
            y_pred = (y_proba >= 0.4).astype(int)

            try:
                aucs.append(float(roc_auc_score(y_va, y_proba)))
            except Exception:
                continue
            f1s.append(float(f1_score(y_va, y_pred)))

        mean_auroc = float(np.mean(aucs)) if aucs else 0.0
        std_auroc = float(np.std(aucs)) if aucs else 0.0
        mean_f1 = float(np.mean(f1s)) if f1s else 0.0
        std_f1 = float(np.std(f1s)) if f1s else 0.0

        if std_auroc > 0.05:
            print("HIGH VARIANCE - possible overfit")

        return {
            "mean_auroc": mean_auroc,
            "std_auroc": std_auroc,
            "mean_f1": mean_f1,
            "std_f1": std_f1,
        }

    def predict_proba(self, X) -> np.ndarray:
        if self.model is None:
            raise ValueError("Model is not trained/loaded.")
        return np.asarray(self.model.predict_proba(X))

    def predict(self, X, threshold: float = 0.4) -> np.ndarray:
        proba = self.predict_proba(X)
        return (proba[:, 1] >= float(threshold)).astype(int)

    def save(self, path: str) -> None:
        if self.model is None:
            raise ValueError("Model is not trained/loaded. Nothing to save.")
        joblib.dump({"model": self.model, "params": self.params}, path)

    @classmethod
    def load(cls, path: str) -> "SepsisXGBModel":
        payload = joblib.load(path)
        obj = cls(params=(payload.get("params") if isinstance(payload, dict) else None))
        if isinstance(payload, dict) and "model" in payload:
            obj.model = payload["model"]
        else:
            obj.model = payload
        return obj
