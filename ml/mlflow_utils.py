from __future__ import annotations

import json
import os
import tempfile
from typing import Any, Dict, List, Optional, Tuple

import joblib
import mlflow
import mlflow.pyfunc
import mlflow.xgboost
from mlflow.tracking import MlflowClient

from ml.models.ensemble_model import SepsisMLflowPyFunc


def get_or_create_experiment(name: str) -> str:
    """Return an active experiment id, restoring it if soft-deleted."""
    client = MlflowClient()
    exp = client.get_experiment_by_name(name)
    if exp is None:
        return client.create_experiment(name)
    if getattr(exp, "lifecycle_stage", None) == "deleted":
        client.restore_experiment(exp.experiment_id)
    return exp.experiment_id


def log_training_run(
    params: Dict[str, Any],
    metrics: Dict[str, float],
    model,
    feature_names: List[str],
    run_name: Optional[str] = None,
    experiment_name: Optional[str] = None,
    model_type: str = "xgboost",
) -> str:
    if experiment_name:
        exp_id = get_or_create_experiment(experiment_name)
    else:
        exp_id = None

    # Sanitize params for MLflow (strings <= 500 chars)
    clean_params = {str(k): str(v)[:490] for k, v in params.items()}
    clean_params["model_type"] = model_type
    clean_params["feature_count"] = str(len(feature_names))

    estimator = getattr(model, "model", model)

    with mlflow.start_run(run_name=run_name, experiment_id=exp_id):
        mlflow.log_params(clean_params)
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()})

        with tempfile.TemporaryDirectory() as tmpdir:
            bundle_path = os.path.join(tmpdir, "model_bundle.joblib")
            joblib.dump(
                {
                    "estimator": estimator,
                    "feature_names": list(feature_names),
                    "model_type": model_type,
                },
                bundle_path,
            )

            # Log unified PyFunc model (works for XGBoost, LightGBM, CatBoost, and Weighted Ensemble)
            mlflow.pyfunc.log_model(
                artifact_path="model",
                python_model=SepsisMLflowPyFunc(),
                artifacts={"model_bundle": bundle_path},
            )

            # Log feature names JSON artifact
            fn_path = os.path.join(tmpdir, "feature_names.json")
            with open(fn_path, "w", encoding="utf-8") as f:
                json.dump({"feature_names": list(feature_names)}, f, ensure_ascii=False, indent=2)
            mlflow.log_artifact(fn_path)

        return mlflow.active_run().info.run_id


def register_model(run_id: str, model_name: str, stage: str = "Staging") -> str:
    client = MlflowClient()
    model_uri = f"runs:/{run_id}/model"
    mv = mlflow.register_model(model_uri=model_uri, name=model_name)

    client.transition_model_version_stage(
        name=model_name,
        version=mv.version,
        stage=stage,
        archive_existing_versions=False,
    )
    return str(mv.version)


def load_production_model_with_metadata(model_name: str) -> Tuple[Any, Dict[str, Any]]:
    """Load the latest Production/Staging model from MLflow Registry with full metadata.

    Supports both unified PyFunc bundles (XGBoost / LightGBM / CatBoost / Ensemble)
    and legacy `mlflow.xgboost` registered versions transparently.
    """
    client = MlflowClient()

    def _pick_model_version() -> Any | None:
        def _version_key(v: Any) -> int:
            try:
                return int(getattr(v, "version", 0))
            except Exception:
                return 0

        try:
            versions = list(client.search_model_versions(f"name='{model_name}'"))
        except Exception:
            versions = []

        if versions:
            for preferred_stage in ("Production", "Staging"):
                stage_versions = [v for v in versions if getattr(v, "current_stage", None) == preferred_stage]
                if stage_versions:
                    return max(stage_versions, key=_version_key)
            return max(versions, key=_version_key)

        try:
            latest = client.get_latest_versions(model_name)
            if latest:
                return latest[0]
        except Exception:
            return None
        return None

    mv = _pick_model_version()
    if mv is None:
        raise RuntimeError(f"No registered model versions found for {model_name}")

    version = str(getattr(mv, "version", "unknown"))
    stage = getattr(mv, "current_stage", None)
    run_id = getattr(mv, "run_id", None)
    model_uri = f"models:/{model_name}/{version}"

    model: Any = None
    feature_names: List[str] = []
    model_type: str = "xgboost"

    # Prefer unified PyFunc bundle (gives direct access to underlying tree models for exact TreeSHAP)
    try:
        pyfunc_model = mlflow.pyfunc.load_model(model_uri)
        python_model = getattr(pyfunc_model, "_model_impl", None)
        inner = getattr(python_model, "python_model", None)
        if inner is not None and hasattr(inner, "estimator"):
            model = inner.estimator
            feature_names = list(getattr(inner, "feature_names", []) or [])
            model_type = str(getattr(inner, "model_type", "xgboost"))
    except Exception:
        model = None

    # Fallback for older mlflow.xgboost versions
    if model is None:
        model = mlflow.xgboost.load_model(model_uri)
        model_type = "xgboost"

    auroc: float | None = None
    auprc: float | None = None
    utility: float | None = None
    optimal_threshold: float | None = None
    ema_alpha: float | None = None

    if run_id:
        try:
            run = client.get_run(run_id)
            rm = run.data.metrics or {}
            rp = run.data.params or {}
            for key in ("test_auroc", "auroc", "val_auroc", "train_auroc"):
                if rm.get(key) is not None:
                    auroc = float(rm[key])
                    break
            if rm.get("test_auprc") is not None:
                auprc = float(rm["test_auprc"])
            if rm.get("test_utility") is not None:
                utility = float(rm["test_utility"])
            if rm.get("optimal_threshold") is not None:
                optimal_threshold = float(rm["optimal_threshold"])
            if rm.get("ema_alpha") is not None:
                ema_alpha = float(rm["ema_alpha"])
            elif rp.get("ema_alpha") is not None:
                ema_alpha = float(rp["ema_alpha"])
            if rp.get("model_type"):
                model_type = str(rp["model_type"])
        except Exception:
            pass

    meta: Dict[str, Any] = {
        "model_name": model_name,
        "model_version": version,
        "model_stage": stage,
        "model_type": model_type,
        "model_auroc": auroc,
        "model_auprc": auprc,
        "model_utility": utility,
        "optimal_threshold": optimal_threshold,
        "ema_alpha": ema_alpha,
        "feature_names": feature_names,
        "model_uri": model_uri,
        "run_id": run_id,
    }
    return model, meta
