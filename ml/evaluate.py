from __future__ import annotations

import os
from typing import Any, Dict, List, Optional, Tuple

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


def _precompute_utility_arrays(
    patient_ids: np.ndarray | pd.Series,
    y_true: np.ndarray | pd.Series,
    dt_early: int = -12,
    dt_optimal: int = -6,
    dt_late: int = 3,
    max_u_tp: float = 1.0,
    min_u_fn: float = -2.0,
    u_fp: float = -0.05,
    u_tn: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, float, float]:
    """Precompute per-row (u_1, u_0) utility vectors for fast repeated threshold evaluation."""
    pids = np.asarray(patient_ids)
    labels = np.asarray(y_true, dtype=np.int8)
    n = len(labels)

    u_1 = np.full(n, u_fp, dtype=np.float64)
    u_0 = np.full(n, u_tn, dtype=np.float64)

    # Identify contiguous patient spans (works even if non-contiguous via factorize + sort)
    _, inv = np.unique(pids, return_inverse=True)
    order = np.argsort(inv, kind="mergesort")
    sorted_inv = inv[order]
    sorted_labels = labels[order]

    change_idx = np.flatnonzero(np.diff(sorted_inv)) + 1
    starts = np.concatenate(([0], change_idx))
    ends = np.concatenate((change_idx, [n]))

    u1_sorted = np.full(n, u_fp, dtype=np.float64)
    u0_sorted = np.full(n, u_tn, dtype=np.float64)

    for s, e in zip(starts, ends):
        seg = sorted_labels[s:e]
        if seg.any():
            m = e - s
            first_pos = int(np.argmax(seg == 1))
            t_sepsis = float(first_pos - dt_optimal)  # first_pos + 6
            dt = np.arange(m, dtype=np.float64) - t_sepsis

            seg_u1 = np.full(m, u_fp, dtype=np.float64)
            early_mask = (dt >= dt_early) & (dt <= dt_optimal)
            seg_u1[early_mask] = max_u_tp * (dt[early_mask] - dt_early) / float(dt_optimal - dt_early)
            late_mask = (dt > dt_optimal) & (dt <= dt_late)
            seg_u1[late_mask] = max_u_tp * (dt_late - dt[late_mask]) / float(dt_late - dt_optimal)
            seg_u1[dt > dt_late] = 0.0

            seg_u0 = np.zeros(m, dtype=np.float64)
            fn_mask = (dt >= dt_optimal) & (dt <= dt_late)
            seg_u0[fn_mask] = min_u_fn * (dt[fn_mask] - dt_optimal) / float(dt_late - dt_optimal)

            u1_sorted[s:e] = seg_u1
            u0_sorted[s:e] = seg_u0

    u_1[order] = u1_sorted
    u_0[order] = u0_sorted
    best_u = float(np.maximum(u_1, u_0).sum())
    inaction_u = float(u_0.sum())
    return u_1, u_0, best_u, inaction_u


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
    """Official PhysioNet/CinC Challenge 2019 normalized Utility Score."""
    u_1, u_0, best_u, inaction_u = _precompute_utility_arrays(
        patient_ids, y_true, dt_early, dt_optimal, dt_late, max_u_tp, min_u_fn, u_fp, u_tn
    )
    preds = np.asarray(y_pred, dtype=np.int8)
    observed_u = float(np.where(preds == 1, u_1, u_0).sum())
    denom = best_u - inaction_u
    if abs(denom) < 1e-12:
        return 0.0
    return float((observed_u - inaction_u) / denom)


def compute_utility_sample_weights(
    patient_ids: np.ndarray | pd.Series,
    y_true: np.ndarray | pd.Series,
    early_pos_weight: float = 10.0,
    late_pos_weight: float = 4.0,
    post_window_pos_weight: float = 0.5,
    pre_onset_neg_weight: float = 0.2,
    neg_weight: float = 1.0,
) -> np.ndarray:
    """Compute Utility-aligned training sample weights strictly from training labels.

    Aligns GBDT gradients with PhysioNet 2019 clinical objectives:
    - Down-weights [-12h, -7h] pre-onset hours (SepsisLabel=0, yet early alert earns Utility > 0)
    - Strongly emphasizes [-6h, 0h] optimal early-detection window (peak TP reward / FN penalty)
    - Moderately weights (0h, +3h] late-detection window
    - Down-weights > +3h post-onset hours where Utility reward is 0
    """
    pids = np.asarray(patient_ids)
    labels = np.asarray(y_true, dtype=np.int8)
    n = len(labels)

    _, inv = np.unique(pids, return_inverse=True)
    order = np.argsort(inv, kind="mergesort")
    sorted_inv = inv[order]
    sorted_labels = labels[order]

    change_idx = np.flatnonzero(np.diff(sorted_inv)) + 1
    starts = np.concatenate(([0], change_idx))
    ends = np.concatenate((change_idx, [n]))

    w_sorted = np.full(n, float(neg_weight), dtype=np.float32)

    for s, e in zip(starts, ends):
        seg = sorted_labels[s:e]
        if seg.any():
            m = e - s
            first_pos = int(np.argmax(seg == 1))
            t_sepsis = float(first_pos + 6)
            dt = np.arange(m, dtype=np.float64) - t_sepsis

            seg_w = np.full(m, float(neg_weight), dtype=np.float32)
            seg_w[(dt >= -12) & (dt < -6)] = float(pre_onset_neg_weight)
            seg_w[(dt >= -6) & (dt <= 0)] = float(early_pos_weight)
            seg_w[(dt > 0) & (dt <= 3)] = float(late_pos_weight)
            seg_w[dt > 3] = float(post_window_pos_weight)
            w_sorted[s:e] = seg_w

    weights = np.empty(n, dtype=np.float32)
    weights[order] = w_sorted
    return weights


def apply_temporal_ema(
    patient_ids: np.ndarray | pd.Series,
    y_proba: np.ndarray,
    alpha: float = 1.0,
) -> np.ndarray:
    """Strictly causal per-patient Exponential Moving Average (EMA) probability smoothing.

    alpha=1.0 returns raw probabilities unchanged; lower alpha reduces single-hour alert jitter.
    """
    probs = np.asarray(y_proba, dtype=np.float64)
    if alpha >= 0.999 or len(probs) == 0:
        return probs.copy()

    a = float(np.clip(alpha, 0.05, 1.0))
    pids = np.asarray(patient_ids)
    out = np.empty_like(probs)

    prev_pid = None
    prev_val = 0.0
    for i in range(len(probs)):
        pid = pids[i]
        p = probs[i]
        if pid != prev_pid:
            prev_val = p
            prev_pid = pid
        else:
            prev_val = a * p + (1.0 - a) * prev_val
        out[i] = prev_val
    return out


def find_optimal_threshold(
    patient_ids: np.ndarray | pd.Series,
    y_true: np.ndarray | pd.Series,
    y_proba: np.ndarray,
    grid: Optional[np.ndarray] = None,
) -> Tuple[float, float]:
    """Find probability threshold maximizing PhysioNet 2019 Utility Score on validation."""
    if grid is None:
        grid = np.linspace(0.05, 0.85, 81)

    u_1, u_0, best_u, inaction_u = _precompute_utility_arrays(patient_ids, y_true)
    denom = best_u - inaction_u
    if abs(denom) < 1e-12:
        return 0.50, 0.0

    probs = np.asarray(y_proba, dtype=np.float64)
    best_thr = 0.50
    best_util = -1e9
    for thr in grid:
        observed_u = float(np.where(probs >= thr, u_1, u_0).sum())
        util = (observed_u - inaction_u) / denom
        if util > best_util:
            best_util = util
            best_thr = float(thr)
    return round(best_thr, 3), float(best_util)


def find_optimal_threshold_and_ema(
    patient_ids: np.ndarray | pd.Series,
    y_true: np.ndarray | pd.Series,
    y_proba: np.ndarray,
    alpha_grid: Tuple[float, ...] = (1.0, 0.7, 0.5, 0.35),
) -> Tuple[float, float, float]:
    """Jointly optimize (threshold, ema_alpha) on validation to maximize PhysioNet Utility Score."""
    u_1, u_0, best_u, inaction_u = _precompute_utility_arrays(patient_ids, y_true)
    denom = best_u - inaction_u
    if abs(denom) < 1e-12:
        return 0.50, 1.0, 0.0

    thr_grid = np.linspace(0.05, 0.85, 81)
    best_thr, best_alpha, best_util = 0.50, 1.0, -1e9

    for alpha in alpha_grid:
        smoothed = apply_temporal_ema(patient_ids, y_proba, alpha=alpha)
        for thr in thr_grid:
            observed_u = float(np.where(smoothed >= thr, u_1, u_0).sum())
            util = (observed_u - inaction_u) / denom
            if util > best_util:
                best_util = util
                best_thr = float(thr)
                best_alpha = float(alpha)

    return round(best_thr, 3), float(best_alpha), float(best_util)


def optimize_ensemble_weights(
    patient_ids: np.ndarray | pd.Series,
    y_true: np.ndarray | pd.Series,
    val_probas: Dict[str, np.ndarray],
    step: float = 0.1,
) -> Tuple[Dict[str, float], float, float, float]:
    """Grid-search simplex weights for 2-3 GBDT models maximizing Val Utility (tie-break AUPRC)."""
    names = list(val_probas.keys())
    if len(names) == 1:
        thr, alpha, util = find_optimal_threshold_and_ema(patient_ids, y_true, val_probas[names[0]])
        return {names[0]: 1.0}, thr, alpha, util

    u_1, u_0, best_u, inaction_u = _precompute_utility_arrays(patient_ids, y_true)
    denom = best_u - inaction_u
    y_arr = np.asarray(y_true, dtype=np.int8)

    # Generate candidate weight vectors on simplex
    steps = int(round(1.0 / step))
    candidates: List[Tuple[float, ...]] = []
    if len(names) == 3:
        for i in range(steps + 1):
            for j in range(steps + 1 - i):
                k = steps - i - j
                candidates.append((i / steps, j / steps, k / steps))
    elif len(names) == 2:
        for i in range(steps + 1):
            candidates.append((i / steps, (steps - i) / steps))
    else:
        eq = tuple(1.0 / len(names) for _ in names)
        candidates.append(eq)

    arrs = [np.asarray(val_probas[n], dtype=np.float64) for n in names]
    # Stage 1: rank candidate weight blends by fast AUPRC + raw Utility
    coarse_thr = np.linspace(0.08, 0.70, 32)
    top_candidates: List[Tuple[float, Tuple[float, ...], np.ndarray]] = []

    for w_vec in candidates:
        blend = np.zeros_like(arrs[0])
        for w, arr in zip(w_vec, arrs):
            if w > 0:
                blend += w * arr
        best_raw_u = -1e9
        if abs(denom) >= 1e-12:
            for thr in coarse_thr:
                u = (float(np.where(blend >= thr, u_1, u_0).sum()) - inaction_u) / denom
                if u > best_raw_u:
                    best_raw_u = u
        ap = float(average_precision_score(y_arr, blend))
        top_candidates.append((best_raw_u + 0.1 * ap, w_vec, blend))

    top_candidates.sort(key=lambda t: t[0], reverse=True)

    # Stage 2: refine top-8 weight vectors jointly with EMA alpha & fine threshold
    best_weights = {n: 1.0 / len(names) for n in names}
    best_thr, best_alpha, best_util = 0.50, 1.0, -1e9

    for _, w_vec, blend in top_candidates[:8]:
        thr, alpha, util = find_optimal_threshold_and_ema(patient_ids, y_true, blend)
        if util > best_util:
            best_util = util
            best_thr = thr
            best_alpha = alpha
            best_weights = {n: round(float(w), 3) for n, w in zip(names, w_vec)}

    return best_weights, best_thr, best_alpha, float(best_util)


def evaluate_probabilities(
    y_test: np.ndarray | pd.Series,
    y_proba: np.ndarray,
    output_dir: Optional[str] = None,
    threshold: float = 0.4,
    patient_ids: Optional[np.ndarray | pd.Series] = None,
    ema_alpha: float = 1.0,
) -> Dict[str, Any]:
    y_true = np.asarray(y_test).astype(int)
    probs = np.asarray(y_proba, dtype=np.float64)
    if patient_ids is not None and ema_alpha < 0.999:
        probs = apply_temporal_ema(patient_ids, probs, alpha=ema_alpha)

    y_pred = (probs >= float(threshold)).astype(int)

    auroc = float(roc_auc_score(y_true, probs))
    auprc = float(average_precision_score(y_true, probs))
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
        print(f"Utility    : {utility:.4f} (PhysioNet 2019 @ thr={threshold:.3f}, ema={ema_alpha:.2f})")
    print(f"F1         : {f1:.4f} (thr={threshold:.3f})")
    print(f"Sensitivity: {sensitivity:.4f}")
    print(f"Specificity: {specificity:.4f}")
    print("Confusion matrix (tn, fp, fn, tp):", (int(tn), int(fp), int(fn), int(tp)))

    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        _plot_roc_curve(y_true, probs, os.path.join(output_dir, "roc_curve.png"))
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


def evaluate_model(
    model,
    X_test,
    y_test,
    output_dir: Optional[str] = None,
    threshold: float = 0.4,
    patient_ids: Optional[np.ndarray | pd.Series] = None,
    ema_alpha: float = 1.0,
) -> Dict[str, Any]:
    y_proba = np.asarray(model.predict_proba(X_test))[:, 1]
    return evaluate_probabilities(
        y_test=y_test,
        y_proba=y_proba,
        output_dir=output_dir,
        threshold=threshold,
        patient_ids=patient_ids,
        ema_alpha=ema_alpha,
    )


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
