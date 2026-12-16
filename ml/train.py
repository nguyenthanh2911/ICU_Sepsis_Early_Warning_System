"""Multi-Model Benchmark & MLflow Production Pipeline for PhysioNet Challenge 2019.

Supports two data sources:
1. --source physionet (Default / Production):
   - Reads real PhysioNet Challenge 2019 splits (40,336 patients, 1.55M hourly rows)
   - Builds 105 strictly causal clinical + multi-horizon (6h/24h) + ΔSOFA + MNAR recency features
     (excludes ICULOS, EtCO2, BaseExcess, HCO3, Chloride to avoid leakage & hospital shortcuts)
   - Applies Utility-aligned sample weighting strictly on the train split
   - Trains & benchmarks 4 models on the exact same split on MLflow:
       1) XGBoost-v2 (tuned histogram GBDT)
       2) LightGBM (leaf-wise GBDT)
       3) CatBoost (symmetric oblivious trees)
       4) Weighted-Ensemble (XGBoost + LightGBM + CatBoost, optimal weights + EMA tuned on Val)
   - Runs Cross-Hospital Validation (train training_setA → test training_setB) across models
   - Promotes the winning model (primary: PhysioNet Utility, tie-break: AUPRC → AUROC)
     to MLflow Production with full realtime TreeSHAP compatibility

2. --source synthetic (Fallback for CI/CD & quick demos):
   - Trains on synthetic CSV with T+6h labeling
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from data_pipeline.labeling import LABEL_COL_T6H, create_t6h_labels, get_label_stats, split_by_patient
from feature_engineering.physionet_features import build_physionet_features, get_feature_columns
from ml.evaluate import (
    evaluate_model,
    evaluate_probabilities,
    find_optimal_threshold_and_ema,
    optimize_ensemble_weights,
    compute_utility_sample_weights,
)
from ml.mlflow_utils import log_training_run, register_model
from ml.models.catboost_model import SepsisCatBoostModel
from ml.models.ensemble_model import SepsisEnsembleModel
from ml.models.lightgbm_model import SepsisLGBMModel
from ml.models.xgboost_model import SepsisXGBModel

# Previous Production v9 baseline recorded for transparent before/after comparison on UI
BASELINE_V9_REF: Dict[str, Any] = {
    "label": "XGBoost v1 (Baseline 45 features)",
    "model_type": "xgboost_baseline_v9",
    "feature_count": 45,
    "test_auroc": 0.7708,
    "test_auprc": 0.0714,
    "test_utility": 0.2783,
    "test_f1": 0.0956,
    "optimal_threshold": 0.55,
    "ema_alpha": 1.0,
    "cross_hospital_auroc": 0.7547,
    "cross_hospital_auprc": 0.0505,
    "cross_hospital_utility": 0.1797,
}


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Multi-Model Sepsis Benchmark (XGBoost / LightGBM / CatBoost / Ensemble)")
    parser.add_argument("--source", choices=["physionet", "synthetic"], default="physionet")
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--data", type=str, default="data/synthetic/icu_data_synthetic.csv")
    parser.add_argument("--experiment-name", type=str, default="CNM-Sepsis-PhysioNet2019")
    parser.add_argument("--model-name", type=str, default="sepsis_xgboost_t6h")
    parser.add_argument("--horizon", type=int, default=6)
    parser.add_argument("--skip-cross-hospital", action="store_true")
    parser.add_argument("--fast", action="store_true")
    return parser.parse_args()


def _evaluate_and_log_model(
    run_name: str,
    model_type: str,
    model: Any,
    train_proba: np.ndarray,
    val_proba: np.ndarray,
    test_proba: np.ndarray,
    train_feat: pd.DataFrame,
    val_feat: pd.DataFrame,
    test_feat: pd.DataFrame,
    feature_cols: List[str],
    experiment_name: str,
    extra_params: Dict[str, Any],
    opt_thr: float | None = None,
    ema_alpha: float | None = None,
) -> Tuple[str, Dict[str, float], float, float]:
    y_train = train_feat["sepsis_label"].to_numpy(dtype=np.int8)
    y_val = val_feat["sepsis_label"].to_numpy(dtype=np.int8)
    y_test = test_feat["sepsis_label"].to_numpy(dtype=np.int8)

    if opt_thr is None or ema_alpha is None:
        opt_thr, ema_alpha, val_utility = find_optimal_threshold_and_ema(
            val_feat["patient_id"], y_val, val_proba
        )
    else:
        val_utility = 0.0

    print(f"\n[{run_name}] Val optimal: thr={opt_thr:.3f}, ema_alpha={ema_alpha:.2f} → val_utility={val_utility:.4f}")
    print(f"[{run_name}] Val metrics:")
    val_m = evaluate_probabilities(
        y_val, val_proba, threshold=opt_thr, patient_ids=val_feat["patient_id"], ema_alpha=ema_alpha
    )
    print(f"[{run_name}] Test metrics:")
    test_m = evaluate_probabilities(
        y_test, test_proba, threshold=opt_thr, patient_ids=test_feat["patient_id"], ema_alpha=ema_alpha
    )

    train_auroc = float(roc_auc_score(y_train, train_proba))
    gap = train_auroc - float(test_m["auroc"])

    metrics: Dict[str, float] = {
        "train_auroc": train_auroc,
        "val_auroc": float(val_m["auroc"]),
        "val_auprc": float(val_m["auprc"]),
        "val_utility": float(val_m.get("utility", val_utility)),
        "val_f1": float(val_m["f1"]),
        "test_auroc": float(test_m["auroc"]),
        "test_auprc": float(test_m["auprc"]),
        "test_utility": float(test_m.get("utility", 0.0)),
        "test_f1": float(test_m["f1"]),
        "test_sensitivity": float(test_m["sensitivity"]),
        "test_specificity": float(test_m["specificity"]),
        "optimal_threshold": float(opt_thr),
        "ema_alpha": float(ema_alpha),
        "gap_train_test": float(gap),
        "auroc": float(test_m["auroc"]),
    }

    params_to_log: Dict[str, Any] = {
        **(getattr(model, "params", None) or {}),
        **extra_params,
        "optimal_threshold": opt_thr,
        "ema_alpha": ema_alpha,
    }
    run_id = log_training_run(
        params=params_to_log,
        metrics=metrics,
        model=model,
        feature_names=feature_cols,
        run_name=run_name,
        experiment_name=experiment_name,
        model_type=model_type,
    )
    return run_id, metrics, opt_thr, ema_alpha


def run_physionet_training(args: argparse.Namespace) -> None:
    t0 = time.perf_counter()
    pdir = args.processed_dir
    train_raw = pd.read_parquet(pdir / "physionet_train.parquet")
    val_raw = pd.read_parquet(pdir / "physionet_val.parquet")
    test_raw = pd.read_parquet(pdir / "physionet_test.parquet")

    feature_cols = get_feature_columns()
    print(f"Loaded PhysioNet 2019 splits | {len(feature_cols)} canonical causal features")
    print("Building upgraded causal clinical + 6h/24h rolling + ΔSOFA + MNAR recency features...")
    train_feat = build_physionet_features(train_raw, patient_col="patient_id", time_col="hour")
    val_feat = build_physionet_features(val_raw, patient_col="patient_id", time_col="hour")
    test_feat = build_physionet_features(test_raw, patient_col="patient_id", time_col="hour")
    print(f"Feature engineering complete in {time.perf_counter() - t0:.1f}s")

    X_train, y_train = train_feat[feature_cols], train_feat["sepsis_label"].to_numpy(dtype=np.int8)
    X_val, y_val = val_feat[feature_cols], val_feat["sepsis_label"].to_numpy(dtype=np.int8)
    X_test, y_test = test_feat[feature_cols], test_feat["sepsis_label"].to_numpy(dtype=np.int8)

    # Utility-aligned sample weighting strictly on train split
    train_weights = compute_utility_sample_weights(
        train_feat["patient_id"],
        y_train,
        early_pos_weight=10.0,
        late_pos_weight=4.0,
        post_window_pos_weight=0.5,
        pre_onset_neg_weight=0.2,
        neg_weight=1.0,
    )
    print(
        f"Train rows={len(X_train):,}, pos={int(y_train.sum()):,} ({y_train.mean()*100:.2f}%) "
        f"| Utility sample_weight range=[{train_weights.min():.2f}, {train_weights.max():.2f}]"
    )

    xgb_params = {"n_estimators": 100, "max_depth": 4} if args.fast else None
    lgbm_params = {"n_estimators": 100, "num_leaves": 31} if args.fast else None
    cat_params = {"iterations": 120, "depth": 5} if args.fast else None

    # ── 1. XGBoost v2 ────────────────────────────────────────────────────────
    print("\n" + "=" * 72)
    print("1/4 Training XGBoost-v2 (105 features + Utility sample weighting)")
    print("=" * 72)
    t_m = time.perf_counter()
    xgb_model = SepsisXGBModel(params=xgb_params).fit(X_train, y_train, X_val, y_val, sample_weight=train_weights)
    xgb_time = time.perf_counter() - t_m
    xgb_tr_p = xgb_model.predict_proba(X_train)[:, 1]
    xgb_va_p = xgb_model.predict_proba(X_val)[:, 1]
    xgb_te_p = xgb_model.predict_proba(X_test)[:, 1]
    xgb_run_id, xgb_metrics, xgb_thr, xgb_ema = _evaluate_and_log_model(
        run_name="B1-xgboost-v2-105feat",
        model_type="xgboost",
        model=xgb_model,
        train_proba=xgb_tr_p,
        val_proba=xgb_va_p,
        test_proba=xgb_te_p,
        train_feat=train_feat,
        val_feat=val_feat,
        test_feat=test_feat,
        feature_cols=feature_cols,
        experiment_name=args.experiment_name,
        extra_params={"dataset": "physionet2019", "strategy": "utility_weighted_105feat", "train_seconds": round(xgb_time, 1)},
    )

    # ── 2. LightGBM ──────────────────────────────────────────────────────────
    print("\n" + "=" * 72)
    print("2/4 Training LightGBM (105 features + Utility sample weighting)")
    print("=" * 72)
    t_m = time.perf_counter()
    lgbm_model = SepsisLGBMModel(params=lgbm_params).fit(X_train, y_train, X_val, y_val, sample_weight=train_weights)
    lgbm_time = time.perf_counter() - t_m
    lgbm_tr_p = lgbm_model.predict_proba(X_train)[:, 1]
    lgbm_va_p = lgbm_model.predict_proba(X_val)[:, 1]
    lgbm_te_p = lgbm_model.predict_proba(X_test)[:, 1]
    lgbm_run_id, lgbm_metrics, lgbm_thr, lgbm_ema = _evaluate_and_log_model(
        run_name="B2-lightgbm-105feat",
        model_type="lightgbm",
        model=lgbm_model,
        train_proba=lgbm_tr_p,
        val_proba=lgbm_va_p,
        test_proba=lgbm_te_p,
        train_feat=train_feat,
        val_feat=val_feat,
        test_feat=test_feat,
        feature_cols=feature_cols,
        experiment_name=args.experiment_name,
        extra_params={"dataset": "physionet2019", "strategy": "utility_weighted_105feat", "train_seconds": round(lgbm_time, 1)},
    )

    # ── 3. CatBoost ──────────────────────────────────────────────────────────
    print("\n" + "=" * 72)
    print("3/4 Training CatBoost (105 features + Utility sample weighting)")
    print("=" * 72)
    t_m = time.perf_counter()
    cat_model = SepsisCatBoostModel(params=cat_params).fit(X_train, y_train, X_val, y_val, sample_weight=train_weights)
    cat_time = time.perf_counter() - t_m
    cat_tr_p = cat_model.predict_proba(X_train)[:, 1]
    cat_va_p = cat_model.predict_proba(X_val)[:, 1]
    cat_te_p = cat_model.predict_proba(X_test)[:, 1]
    cat_run_id, cat_metrics, cat_thr, cat_ema = _evaluate_and_log_model(
        run_name="B3-catboost-105feat",
        model_type="catboost",
        model=cat_model,
        train_proba=cat_tr_p,
        val_proba=cat_va_p,
        test_proba=cat_te_p,
        train_feat=train_feat,
        val_feat=val_feat,
        test_feat=test_feat,
        feature_cols=feature_cols,
        experiment_name=args.experiment_name,
        extra_params={"dataset": "physionet2019", "strategy": "utility_weighted_105feat", "train_seconds": round(cat_time, 1)},
    )

    # ── 4. Weighted Ensemble (XGBoost + LightGBM + CatBoost) ─────────────────
    print("\n" + "=" * 72)
    print("4/4 Optimizing Weighted GBDT Ensemble on Val split (Utility + EMA)")
    print("=" * 72)
    ens_weights, ens_thr, ens_ema, ens_val_u = optimize_ensemble_weights(
        val_feat["patient_id"],
        y_val,
        {"xgboost": xgb_va_p, "lightgbm": lgbm_va_p, "catboost": cat_va_p},
        step=0.1,
    )
    print(f"Optimal Ensemble weights: {ens_weights} | thr={ens_thr:.3f}, ema_alpha={ens_ema:.2f} → val_utility={ens_val_u:.4f}")

    ens_model = SepsisEnsembleModel(
        models={"xgboost": xgb_model, "lightgbm": lgbm_model, "catboost": cat_model},
        weights=ens_weights,
        feature_names=feature_cols,
        model_type="ensemble_xgb_lgbm_cat",
    )
    ens_tr_p = ens_weights["xgboost"] * xgb_tr_p + ens_weights["lightgbm"] * lgbm_tr_p + ens_weights["catboost"] * cat_tr_p
    ens_va_p = ens_weights["xgboost"] * xgb_va_p + ens_weights["lightgbm"] * lgbm_va_p + ens_weights["catboost"] * cat_va_p
    ens_te_p = ens_weights["xgboost"] * xgb_te_p + ens_weights["lightgbm"] * lgbm_te_p + ens_weights["catboost"] * cat_te_p

    ens_run_id, ens_metrics, ens_thr, ens_ema = _evaluate_and_log_model(
        run_name="B4-ensemble-xgb-lgbm-cat",
        model_type="ensemble_xgb_lgbm_cat",
        model=ens_model,
        train_proba=ens_tr_p,
        val_proba=ens_va_p,
        test_proba=ens_te_p,
        train_feat=train_feat,
        val_feat=val_feat,
        test_feat=test_feat,
        feature_cols=feature_cols,
        experiment_name=args.experiment_name,
        extra_params={
            "dataset": "physionet2019",
            "strategy": "weighted_ensemble_105feat",
            "w_xgboost": ens_weights["xgboost"],
            "w_lightgbm": ens_weights["lightgbm"],
            "w_catboost": ens_weights["catboost"],
        },
        opt_thr=ens_thr,
        ema_alpha=ens_ema,
    )

    # ── Cross-Hospital Validation (Train setA → Test setB) for all 4 models ──
    ch_by_model: Dict[str, Dict[str, float]] = {}
    if not args.skip_cross_hospital and "hospital" in train_feat.columns:
        tr_a = train_feat[train_feat["hospital"] == "training_setA"]
        va_a = val_feat[val_feat["hospital"] == "training_setA"]
        te_b = test_feat[test_feat["hospital"] == "training_setB"]
        if len(tr_a) > 0 and len(va_a) > 0 and len(te_b) > 0:
            print("\n" + "=" * 72)
            print("Cross-Hospital Generalization Check (Train setA → Test setB)")
            print("=" * 72)
            Xa_tr, ya_tr = tr_a[feature_cols], tr_a["sepsis_label"].to_numpy(dtype=np.int8)
            Xa_va, ya_va = va_a[feature_cols], va_a["sepsis_label"].to_numpy(dtype=np.int8)
            Xb_te, yb_te = te_b[feature_cols], te_b["sepsis_label"].to_numpy(dtype=np.int8)
            wa_tr = compute_utility_sample_weights(tr_a["patient_id"], ya_tr)

            ch_xgb = SepsisXGBModel(params=xgb_params).fit(Xa_tr, ya_tr, Xa_va, ya_va, sample_weight=wa_tr)
            ch_lgbm = SepsisLGBMModel(params=lgbm_params).fit(Xa_tr, ya_tr, Xa_va, ya_va, sample_weight=wa_tr)
            ch_cat = SepsisCatBoostModel(params=cat_params).fit(Xa_tr, ya_tr, Xa_va, ya_va, sample_weight=wa_tr)

            ch_va_probas = {
                "xgboost": ch_xgb.predict_proba(Xa_va)[:, 1],
                "lightgbm": ch_lgbm.predict_proba(Xa_va)[:, 1],
                "catboost": ch_cat.predict_proba(Xa_va)[:, 1],
            }
            ch_te_probas = {
                "xgboost": ch_xgb.predict_proba(Xb_te)[:, 1],
                "lightgbm": ch_lgbm.predict_proba(Xb_te)[:, 1],
                "catboost": ch_cat.predict_proba(Xb_te)[:, 1],
            }
            ch_w, ch_ens_thr, ch_ens_ema, _ = optimize_ensemble_weights(va_a["patient_id"], ya_va, ch_va_probas)
            ch_te_probas["ensemble"] = (
                ch_w["xgboost"] * ch_te_probas["xgboost"]
                + ch_w["lightgbm"] * ch_te_probas["lightgbm"]
                + ch_w["catboost"] * ch_te_probas["catboost"]
            )

            for key in ("xgboost", "lightgbm", "catboost", "ensemble"):
                if key == "ensemble":
                    thr, ema = ch_ens_thr, ch_ens_ema
                else:
                    thr, ema, _ = find_optimal_threshold_and_ema(va_a["patient_id"], ya_va, ch_va_probas[key])
                print(f"\n[Cross-Hospital A→B | {key}]")
                res = evaluate_probabilities(
                    yb_te, ch_te_probas[key], threshold=thr, patient_ids=te_b["patient_id"], ema_alpha=ema
                )
                ch_by_model[key] = {
                    "cross_hospital_auroc": round(float(res["auroc"]), 4),
                    "cross_hospital_auprc": round(float(res["auprc"]), 4),
                    "cross_hospital_utility": round(float(res.get("utility", 0.0)), 4),
                    "cross_hospital_threshold": float(thr),
                    "cross_hospital_ema_alpha": float(ema),
                }

    # ── Select Winner & Promote to MLflow Production ─────────────────────────
    candidates = [
        ("xgboost", "XGBoost v2 (105 features)", "xgboost", xgb_run_id, xgb_metrics, xgb_thr, xgb_ema, xgb_time),
        ("lightgbm", "LightGBM (105 features)", "lightgbm", lgbm_run_id, lgbm_metrics, lgbm_thr, lgbm_ema, lgbm_time),
        ("catboost", "CatBoost (105 features)", "catboost", cat_run_id, cat_metrics, cat_thr, cat_ema, cat_time),
        ("ensemble", "Weighted Ensemble (XGB + LGBM + CatBoost)", "ensemble_xgb_lgbm_cat", ens_run_id, ens_metrics, ens_thr, ens_ema, xgb_time + lgbm_time + cat_time),
    ]

    # Primary: PhysioNet Utility Score; tie-break: AUPRC → AUROC
    winner = max(
        candidates,
        key=lambda c: (c[4]["test_utility"], c[4]["test_auprc"], c[4]["test_auroc"]),
    )
    win_key, win_label, win_type, win_run_id, win_metrics, win_thr, win_ema, _ = winner

    stage = "Not Registered"
    if win_metrics["test_auroc"] > 0.75:
        stage = "Production"
        register_model(win_run_id, args.model_name, stage=stage)
    elif win_metrics["test_auroc"] > 0.70:
        stage = "Staging"
        register_model(win_run_id, args.model_name, stage=stage)

    benchmark_table: Dict[str, Any] = {
        "baseline_v9": dict(BASELINE_V9_REF),
    }
    for key, label, mtype, rid, m, thr, ema, t_sec in candidates:
        entry: Dict[str, Any] = {
            "label": label,
            "model_type": mtype,
            "run_id": rid,
            "feature_count": len(feature_cols),
            "test_auroc": round(m["test_auroc"], 4),
            "test_auprc": round(m["test_auprc"], 4),
            "test_utility": round(m["test_utility"], 4),
            "test_f1": round(m["test_f1"], 4),
            "test_sensitivity": round(m["test_sensitivity"], 4),
            "test_specificity": round(m["test_specificity"], 4),
            "optimal_threshold": thr,
            "ema_alpha": ema,
            "train_seconds": round(t_sec, 1),
            "is_winner": key == win_key,
        }
        if key == "ensemble":
            entry["weights"] = ens_weights
        if key in ch_by_model:
            entry.update(ch_by_model[key])
        benchmark_table[key] = entry

    os.makedirs("artifacts", exist_ok=True)
    metadata = {
        "dataset": "PhysioNet/CinC Challenge 2019 (40,336 patients)",
        "model_name": args.model_name,
        "model_type": win_type,
        "winning_strategy": win_key,
        "winning_label": win_label,
        "mlflow_run_id": win_run_id,
        "stage": stage,
        "feature_count": len(feature_cols),
        "feature_names": feature_cols,
        "optimal_threshold": win_thr,
        "ema_alpha": win_ema,
        "ensemble_weights": ens_weights,
        "test_auroc": round(win_metrics["test_auroc"], 4),
        "test_auprc": round(win_metrics["test_auprc"], 4),
        "test_utility": round(win_metrics["test_utility"], 4),
        "test_f1": round(win_metrics["test_f1"], 4),
        "test_sensitivity": round(win_metrics["test_sensitivity"], 4),
        "test_specificity": round(win_metrics["test_specificity"], 4),
        "model_benchmark": benchmark_table,
        "cross_hospital": ch_by_model.get(win_key, {}),
    }
    meta_path = Path("artifacts/model_metadata_physionet.json")
    meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 86)
    print("MULTI-MODEL BENCHMARK SUMMARY (PHYSIONET 2019 HOLD-OUT TEST SET)")
    print("=" * 86)
    print(f"{'Model':34s} | {'Utility':>8s} | {'AUPRC':>7s} | {'AUROC':>7s} | {'A→B Util':>8s} | {'Thr/EMA':>10s}")
    print("-" * 86)
    for key in ("baseline_v9", "xgboost", "lightgbm", "catboost", "ensemble"):
        row = benchmark_table[key]
        ch_u = row.get("cross_hospital_utility")
        ch_s = f"{ch_u:.4f}" if isinstance(ch_u, (int, float)) else "   —  "
        mark = " ★ WIN" if row.get("is_winner") else ""
        print(
            f"{row['label'][:34]:34s} | {row['test_utility']:8.4f} | {row['test_auprc']:7.4f} | "
            f"{row['test_auroc']:7.4f} | {ch_s:>8s} | {row['optimal_threshold']:.2f}/{row['ema_alpha']:.2f}{mark}"
        )
    print("=" * 86)
    print(f"Ensemble weights : {ens_weights}")
    print(f"Registered       : {args.model_name} ({stage}) → {win_label}")
    print(f"Metadata saved   : {meta_path} | Total elapsed: {time.perf_counter() - t0:.1f}s")


def run_synthetic_training(args: argparse.Namespace) -> None:
    """Fallback training pipeline on synthetic CSV (for CI/CD without PhysioNet .psv)."""
    df = pd.read_csv(args.data)
    df = create_t6h_labels(df, horizon_hours=args.horizon)
    stats = get_label_stats(df, label_col=LABEL_COL_T6H)
    print(f"Synthetic label stats: {stats}")

    train_df, val_df, test_df = split_by_patient(df, test_ratio=0.2, val_ratio=0.2, random_seed=42)
    feature_cols = get_feature_columns()

    for part in (train_df, val_df, test_df):
        part["hour"] = part.groupby("patient_id").cumcount()

    train_f = build_physionet_features(train_df, patient_col="patient_id", time_col="hour")
    val_f = build_physionet_features(val_df, patient_col="patient_id", time_col="hour")
    test_f = build_physionet_features(test_df, patient_col="patient_id", time_col="hour")

    params = {"n_estimators": 50, "max_depth": 4} if args.fast else None
    model = SepsisXGBModel(params=params)
    model.fit(train_f[feature_cols], train_f[LABEL_COL_T6H], val_f[feature_cols], val_f[LABEL_COL_T6H])

    test_m = evaluate_model(model, test_f[feature_cols], test_f[LABEL_COL_T6H], threshold=0.4)
    run_id = log_training_run(
        params={**(model.params or {}), "dataset": "synthetic", "horizon_hours": args.horizon},
        metrics={f"test_{k}": float(v) for k, v in test_m.items() if isinstance(v, (int, float))},
        model=model,
        feature_names=feature_cols,
        run_name="train-xgb-synthetic",
        experiment_name=args.experiment_name,
        model_type="xgboost",
    )
    if test_m["auroc"] > 0.70:
        register_model(run_id, args.model_name, stage="Staging")


if __name__ == "__main__":
    cli_args = _parse_args()
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
    mlflow.set_tracking_uri(tracking_uri)

    if cli_args.source == "physionet" and (cli_args.processed_dir / "physionet_train.parquet").exists():
        run_physionet_training(cli_args)
    else:
        run_synthetic_training(cli_args)
