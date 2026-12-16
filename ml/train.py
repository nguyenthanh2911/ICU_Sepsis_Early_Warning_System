"""Training & MLflow A/B Experiment Pipeline for ICU Sepsis Early Warning.

Supports two data sources:
1. --source physionet (Default / Production):
   - Reads real PhysioNet Challenge 2019 splits (40,336 patients, 1.55M hourly rows)
   - Builds 45 shared causal clinical + rolling-6h + MNAR features (no ICULOS/EtCO2)
   - Runs A/B comparison on MLflow:
       * Run A: 100% Real PhysioNet 2019 (native XGBoost NaN handling + scale_pos_weight)
       * Run B: Real PhysioNet 2019 + Physiological Synthetic Sepsis Augmentation
   - Runs Cross-Hospital Validation (train setA → test setB) to verify generalization
   - Optimizes alert threshold on Val using official PhysioNet 2019 Utility Score
   - Promotes the winning A/B model to MLflow Production & saves metadata JSON

2. --source synthetic (Fallback for CI/CD & quick demos):
   - Trains on synthetic CSV with T+6h labeling
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import mlflow
import numpy as np
import pandas as pd

from data_pipeline.data_generator import augment_sepsis_patients
from data_pipeline.labeling import LABEL_COL_T6H, create_t6h_labels, get_label_stats, split_by_patient
from feature_engineering.physionet_features import build_physionet_features, get_feature_columns
from ml.evaluate import compute_physionet_utility, evaluate_model, find_optimal_threshold
from ml.mlflow_utils import log_training_run, register_model
from ml.models.xgboost_model import SepsisXGBModel


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train Sepsis XGBoost T+6h (PhysioNet 2019 A/B + MLflow)")
    parser.add_argument("--source", choices=["physionet", "synthetic"], default="physionet")
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--data", type=str, default="data/synthetic/icu_data_synthetic.csv")
    parser.add_argument("--experiment-name", type=str, default="CNM-Sepsis-PhysioNet2019")
    parser.add_argument("--model-name", type=str, default="sepsis_xgboost_t6h")
    parser.add_argument("--horizon", type=int, default=6)
    parser.add_argument("--aug-multiplier", type=int, default=1)
    parser.add_argument("--skip-ab", action="store_true", help="Chỉ chạy Run A (bỏ qua A/B Synthetic Augmentation)")
    parser.add_argument("--skip-cross-hospital", action="store_true")
    parser.add_argument("--fast", action="store_true")
    parser.add_argument("--augment", action="store_true", help="Synthetic mode flag (compatibility)")
    return parser.parse_args()


def _train_and_log_physionet_run(
    run_name: str,
    train_feat: pd.DataFrame,
    val_feat: pd.DataFrame,
    test_feat: pd.DataFrame,
    feature_cols: List[str],
    experiment_name: str,
    params: Dict[str, Any] | None,
    extra_params: Dict[str, Any],
) -> Tuple[SepsisXGBModel, str, Dict[str, float], float]:
    X_train, y_train = train_feat[feature_cols], train_feat["sepsis_label"].to_numpy(dtype=np.int8)
    X_val, y_val = val_feat[feature_cols], val_feat["sepsis_label"].to_numpy(dtype=np.int8)
    X_test, y_test = test_feat[feature_cols], test_feat["sepsis_label"].to_numpy(dtype=np.int8)

    print(f"\n--- Training [{run_name}] | train={len(X_train):,} rows, pos={int(y_train.sum()):,} ({y_train.mean()*100:.2f}%) ---")
    model = SepsisXGBModel(params=params)
    model.fit(X_train, y_train, X_val, y_val)

    # Optimize threshold on validation split using official PhysioNet Utility Score
    val_proba = model.predict_proba(X_val)[:, 1]
    opt_thr, val_utility = find_optimal_threshold(val_feat["patient_id"], y_val, val_proba)
    print(f"Optimal threshold on Val (PhysioNet Utility): thr={opt_thr:.3f} → val_utility={val_utility:.4f}")

    print(f"\n[{run_name}] Val metrics:")
    val_m = evaluate_model(model, X_val, y_val, threshold=opt_thr, patient_ids=val_feat["patient_id"])
    print(f"\n[{run_name}] Test metrics:")
    test_m = evaluate_model(model, X_test, y_test, threshold=opt_thr, patient_ids=test_feat["patient_id"])

    train_proba = model.predict_proba(X_train)[:, 1]
    from sklearn.metrics import roc_auc_score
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
        "gap_train_test": float(gap),
        "auroc": float(test_m["auroc"]),
    }

    run_id = log_training_run(
        params={**(model.params or {}), **extra_params, "optimal_threshold": opt_thr},
        metrics=metrics,
        model=model,
        feature_names=feature_cols,
        run_name=run_name,
        experiment_name=experiment_name,
    )
    return model, run_id, metrics, opt_thr


def run_physionet_training(args: argparse.Namespace) -> None:
    pdir = args.processed_dir
    train_raw = pd.read_parquet(pdir / "physionet_train.parquet")
    val_raw = pd.read_parquet(pdir / "physionet_val.parquet")
    test_raw = pd.read_parquet(pdir / "physionet_test.parquet")

    feature_cols = get_feature_columns()
    print(f"Loaded PhysioNet 2019 splits | {len(feature_cols)} features")
    print("Building causal clinical + 6h rolling + MNAR features...")
    train_feat_real = build_physionet_features(train_raw, patient_col="patient_id", time_col="hour")
    val_feat = build_physionet_features(val_raw, patient_col="patient_id", time_col="hour")
    test_feat = build_physionet_features(test_raw, patient_col="patient_id", time_col="hour")

    params: Dict[str, Any] | None = {"n_estimators": 80, "max_depth": 4} if args.fast else None

    # ── Run A: 100% Real PhysioNet 2019 ──────────────────────────────
    _model_a, run_a_id, metrics_a, thr_a = _train_and_log_physionet_run(
        run_name="A-physionet-real",
        train_feat=train_feat_real,
        val_feat=val_feat,
        test_feat=test_feat,
        feature_cols=feature_cols,
        experiment_name=args.experiment_name,
        params=params,
        extra_params={"dataset": "physionet2019", "strategy": "real_only", "aug_multiplier": 0},
    )

    ab_results: Dict[str, Any] = {
        "A_real_only": {
            "run_id": run_a_id,
            "test_auroc": metrics_a["test_auroc"],
            "test_auprc": metrics_a["test_auprc"],
            "test_utility": metrics_a["test_utility"],
            "optimal_threshold": thr_a,
        }
    }

    best_name, best_run_id, best_metrics, best_thr = "A_real_only", run_a_id, metrics_a, thr_a

    # ── Run B: Real PhysioNet + Physiological Synthetic Augmentation ─
    if not args.skip_ab:
        print(f"\nGenerating physiological synthetic augmentation (multiplier={args.aug_multiplier}) strictly on train split...")
        train_raw_aug = augment_sepsis_patients(train_raw, multiplier=args.aug_multiplier, noise_scale=0.04, random_seed=42)
        train_feat_aug = build_physionet_features(train_raw_aug, patient_col="patient_id", time_col="hour")

        _model_b, run_b_id, metrics_b, thr_b = _train_and_log_physionet_run(
            run_name="B-physionet-real+syn-aug",
            train_feat=train_feat_aug,
            val_feat=val_feat,
            test_feat=test_feat,
            feature_cols=feature_cols,
            experiment_name=args.experiment_name,
            params=params,
            extra_params={"dataset": "physionet2019", "strategy": "real_plus_syn_aug", "aug_multiplier": args.aug_multiplier},
        )

        ab_results["B_real_plus_syn_aug"] = {
            "run_id": run_b_id,
            "test_auroc": metrics_b["test_auroc"],
            "test_auprc": metrics_b["test_auprc"],
            "test_utility": metrics_b["test_utility"],
            "optimal_threshold": thr_b,
        }

        # Select winner by primary metric: PhysioNet Utility Score (tie-break: AUPRC)
        score_a = (metrics_a["test_utility"], metrics_a["test_auprc"], metrics_a["test_auroc"])
        score_b = (metrics_b["test_utility"], metrics_b["test_auprc"], metrics_b["test_auroc"])
        if score_b > score_a:
            best_name, best_run_id, best_metrics, best_thr = "B_real_plus_syn_aug", run_b_id, metrics_b, thr_b

    # ── Cross-Hospital Validation (Hospital A → Hospital B) ──────────
    cross_hospital_metrics: Dict[str, float] = {}
    if not args.skip_cross_hospital and "hospital" in train_feat_real.columns:
        all_a = train_feat_real[train_feat_real["hospital"] == "training_setA"]
        val_a = val_feat[val_feat["hospital"] == "training_setA"]
        test_b = test_feat[test_feat["hospital"] == "training_setB"]
        if len(all_a) > 0 and len(val_a) > 0 and len(test_b) > 0:
            print("\n--- Cross-Hospital Generalization Check (Train setA → Test setB) ---")
            ch_model = SepsisXGBModel(params=params)
            ch_model.fit(
                all_a[feature_cols], all_a["sepsis_label"].to_numpy(dtype=np.int8),
                val_a[feature_cols], val_a["sepsis_label"].to_numpy(dtype=np.int8),
            )
            ch_val_proba = ch_model.predict_proba(val_a[feature_cols])[:, 1]
            ch_thr, _ = find_optimal_threshold(val_a["patient_id"], val_a["sepsis_label"], ch_val_proba)
            ch_res = evaluate_model(
                ch_model, test_b[feature_cols], test_b["sepsis_label"],
                threshold=ch_thr, patient_ids=test_b["patient_id"],
            )
            cross_hospital_metrics = {
                "cross_hospital_auroc": float(ch_res["auroc"]),
                "cross_hospital_auprc": float(ch_res["auprc"]),
                "cross_hospital_utility": float(ch_res.get("utility", 0.0)),
                "cross_hospital_threshold": float(ch_thr),
            }

    # ── Register Winner to MLflow Production ─────────────────────────
    stage = "Not Registered"
    if best_metrics["test_auroc"] > 0.75:
        stage = "Production"
        register_model(best_run_id, args.model_name, stage=stage)
    elif best_metrics["test_auroc"] > 0.70:
        stage = "Staging"
        register_model(best_run_id, args.model_name, stage=stage)

    # Save metadata JSON for ML Service & System Dashboard
    os.makedirs("artifacts", exist_ok=True)
    metadata = {
        "dataset": "PhysioNet/CinC Challenge 2019 (40,336 patients)",
        "model_name": args.model_name,
        "winning_strategy": best_name,
        "mlflow_run_id": best_run_id,
        "stage": stage,
        "feature_names": feature_cols,
        "optimal_threshold": best_thr,
        "test_auroc": round(best_metrics["test_auroc"], 4),
        "test_auprc": round(best_metrics["test_auprc"], 4),
        "test_utility": round(best_metrics["test_utility"], 4),
        "test_f1": round(best_metrics["test_f1"], 4),
        "test_sensitivity": round(best_metrics["test_sensitivity"], 4),
        "test_specificity": round(best_metrics["test_specificity"], 4),
        "ab_comparison": ab_results,
        "cross_hospital": cross_hospital_metrics,
    }
    meta_path = Path("artifacts/model_metadata_physionet.json")
    meta_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 72)
    print("A/B COMPARISON SUMMARY (PHYSIONET 2019 HOLD-OUT TEST SET)")
    print("=" * 72)
    for k, v in ab_results.items():
        marker = "  <-- WINNER" if k == best_name else ""
        print(
            f"- {k:20s}: Utility={v['test_utility']:.4f} | AUPRC={v['test_auprc']:.4f} "
            f"| AUROC={v['test_auroc']:.4f} | thr={v['optimal_threshold']:.3f}{marker}"
        )
    if cross_hospital_metrics:
        print(
            f"- Cross-Hospital (A→B): Utility={cross_hospital_metrics['cross_hospital_utility']:.4f} "
            f"| AUPRC={cross_hospital_metrics['cross_hospital_auprc']:.4f} "
            f"| AUROC={cross_hospital_metrics['cross_hospital_auroc']:.4f}"
        )
    print(f"Registered: {args.model_name} ({stage}) | Metadata saved → {meta_path}")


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
    )
    if test_m["auroc"] > 0.70:
        register_model(run_id, args.model_name, stage="Staging")
    joblib.dump(feature_cols, "artifacts/feature_columns.joblib")


if __name__ == "__main__":
    cli_args = _parse_args()
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://localhost:5000")
    mlflow.set_tracking_uri(tracking_uri)

    if cli_args.source == "physionet" and (cli_args.processed_dir / "physionet_train.parquet").exists():
        run_physionet_training(cli_args)
    else:
        run_synthetic_training(cli_args)
