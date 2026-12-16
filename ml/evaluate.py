from __future__ import annotations

import os
from typing import Any, Dict, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_physionet_utility(
    patient_ids: np.ndarray | pd.Series,
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
    dt_early: int = -12,
    dt_optimal: int = -6,
    dt_late: int = 3,
    max_u_tp: float = 1.0,
    min_u_fn: float = -2.0,
    u_fp: float = -0.05,
    u_tn: float = 0.0,
) -> float:
    """Official PhysioNet/CinC Challenge 2019 normalized Utility Score.

    In PhysioNet 2019, SepsisLabel switches to 1 at t_sepsis - 6 (i.e. dt_optimal).
    Early detection up to 12h before t_sepsis earns linear reward peaking at +1.0
    at t_sepsis - 6; late detection decays to 0 by t_sepsis + 3; false alarms
    cost -0.05; missed sepsis incurs up to -2.0 penalty.
    """
    df = pd.DataFrame(
        {
            "pid": np.asarray(patient_ids),
            "y_true": np.asarray(y_true, dtype=np.int8),
            "y_pred": np.asarray(y_pred, dtype=np.int8),
        }
    )

    observed_u = 0.0
    best_u = 0.0
    inaction_u = 0.0

    for _pid, grp in df.groupby("pid", sort=False):
        labels = grp["y_true"].to_numpy()
        preds = grp["y_pred"].to_numpy()
        n = len(labels)
        t = np.arange(n, dtype=float)

        if labels.any():
            first_pos = int(np.argmax(labels == 1))
            t_sepsis = float(first_pos - dt_optimal)  # first_pos + 6
            dt = t - t_sepsis

            # Utility when predicting 1 at each hour
            u_1 = np.full(n, u_fp, dtype=float)
            early_mask = (dt >= dt_early) & (dt <= dt_optimal)
            u_1[early_mask] = max_u_tp * (dt[early_mask] - dt_early) / float(dt_optimal - dt_early)
            late_mask = (dt > dt_optimal) & (dt <= dt_late)
            u_1[late_mask] = max_u_tp * (dt_late - dt[late_mask]) / float(dt_late - dt_optimal)
            u_1[dt > dt_late] = 0.0

            # Utility when predicting 0 at each hour
            u_0 = np.zeros(n, dtype=float)
            fn_mask = (dt >= dt_optimal) & (dt <= dt_late)
            u_0[fn_mask] = min_u_fn * (dt[fn_mask] - dt_optimal) / float(dt_late - dt_optimal)
        else:
            u_1 = np.full(n, u_fp, dtype=float)
            u_0 = np.full(n, u_tn, dtype=float)

        observed_u += float(np.where(preds == 1, u_1, u_0).sum())
        best_u += float(np.maximum(u_1, u_0).sum())
        inaction_u += float(u_0.sum())

    denom = best_u - inaction_u
    if abs(denom) < 1e-12:
        return 0.0
    return float((observed_u - inaction_u) / denom)


def find_optimal_threshold(
    patient_ids: np.ndarray | pd.Series,
    y_true: np.ndarray | pd.Series,
    y_proba: np.ndarray,
    grid: Optional[np.ndarray] = None,
) -> Tuple[float, float]:
    """Find probability threshold maximizing PhysioNet 2019 Utility Score on validation."""
    if grid is None:
        grid = np.linspace(0.20, 0.85, 14)

    best_thr = 0.50
    best_util = -1e9
    for thr in grid:
        preds = (y_proba >= thr).astype(np.int8)
        util = compute_physionet_utility(patient_ids, y_true, preds)
        if util > best_util:
            best_util = util
            best_thr = float(thr)
    return round(best_thr, 3), float(best_util)


def evaluate_model(
    model,
    X_test,
    y_test,
    output_dir: Optional[str] = None,
    threshold: float = 0.4,
    patient_ids: Optional[np.ndarray | pd.Series] = None,
) -> Dict[str, Any]:
    y_true = np.asarray(y_test).astype(int)
    y_proba = np.asarray(model.predict_proba(X_test))[:, 1]
    y_pred = (y_proba >= float(threshold)).astype(int)

    auroc = float(roc_auc_score(y_true, y_proba))
    auprc = float(average_precision_score(y_true, y_proba))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    sensitivity = float(recall_score(y_true, y_pred, zero_division=0))

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0

    utility = (
        compute_physionet_utility(patient_ids, y_true, y_pred)
        if patient_ids is not None
        else None
    )

    print(f"AUROC      : {auroc:.4f}")
    print(f"AUPRC      : {auprc:.4f}")
    if utility is not None:
        print(f"Utility    : {utility:.4f} (PhysioNet 2019 @ thr={threshold:.3f})")
    print(f"F1         : {f1:.4f} (thr={threshold:.3f})")
    print(f"Sensitivity: {sensitivity:.4f}")
    print(f"Specificity: {specificity:.4f}")
    print("Confusion matrix (tn, fp, fn, tp):", (int(tn), int(fp), int(fn), int(tp)))

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        _plot_roc_curve(y_true, y_proba, os.path.join(output_dir, "roc_curve.png"))
        _plot_confusion_matrix((tn, fp, fn, tp), os.path.join(output_dir, "confusion_matrix.png"))

    result: Dict[str, Any] = {
        "auroc": auroc,
        "auprc": auprc,
        "f1": f1,
        "sensitivity": sensitivity,
        "specificity": specificity,
    }
    if utility is not None:
        result["utility"] = utility
    return result


def _plot_roc_curve(y_true: np.ndarray, y_proba: np.ndarray, path: str) -> None:
    import matplotlib.pyplot as plt

    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc_val = roc_auc_score(y_true, y_proba)

    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, label=f"AUROC={auc_val:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(path)
    plt.close()


def _plot_confusion_matrix(cm_tuple, path: str) -> None:
    import matplotlib.pyplot as plt

    tn, fp, fn, tp = cm_tuple
    cm = np.array([[tn, fp], [fn, tp]], dtype=int)

    plt.figure(figsize=(5, 4))
    plt.imshow(cm, cmap="Blues")
    plt.title("Confusion Matrix")
    plt.xticks([0, 1], ["Pred 0", "Pred 1"])
    plt.yticks([0, 1], ["True 0", "True 1"])

    for (i, j), val in np.ndenumerate(cm):
        plt.text(j, i, str(val), ha="center", va="center")

    plt.colorbar()
    plt.tight_layout()
    plt.savefig(path)
    plt.close()
