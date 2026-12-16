from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


class VitalRequest(BaseModel):
    patient_id: str
    timestamp: datetime

    # 7 core vitals (nullable to faithfully accept real PhysioNet hourly observations)
    heart_rate: Optional[float] = Field(default=None, ge=20, le=250)
    systolic_bp: Optional[float] = Field(default=None, ge=40, le=300)
    diastolic_bp: Optional[float] = Field(default=None, ge=20, le=200)
    map: Optional[float] = Field(default=None, ge=20, le=250)
    temperature: Optional[float] = Field(default=None, ge=30, le=45)
    spo2: Optional[float] = Field(default=None, ge=50, le=100)
    respiratory_rate: Optional[float] = Field(default=None, ge=4, le=60)

    # 10 core labs
    lactate: Optional[float] = None
    wbc: Optional[float] = None
    creatinine: Optional[float] = None
    bilirubin: Optional[float] = None
    platelet: Optional[float] = None
    bun: Optional[float] = None
    glucose: Optional[float] = None
    potassium: Optional[float] = None
    hgb: Optional[float] = None
    hct: Optional[float] = None

    # 8 additional balanced PhysioNet labs (optional)
    fio2: Optional[float] = None
    ph: Optional[float] = None
    paco2: Optional[float] = None
    calcium: Optional[float] = None
    magnesium: Optional[float] = None
    phosphate: Optional[float] = None
    ast: Optional[float] = None
    ptt: Optional[float] = None

    # Demographics & admission context
    age: Optional[float] = Field(default=None, ge=0, le=120)
    gender: Optional[float] = Field(default=None, ge=0, le=1)
    hosp_adm_time: Optional[float] = None
    unit1: Optional[float] = None
    unit2: Optional[float] = None


class FeatureExplanation(BaseModel):
    feature: str
    shap_value: float


class EarlyWarningResult(BaseModel):
    early_warning_probability: float    # 0.0 - 1.0
    early_warning_level: str            # LOW / MEDIUM / HIGH
    time_window_minutes: int            # = 360
    trend_score: float
    rate_of_change_score: float
    threshold_score: float
    contributing_factors: List[str]


class PredictionResponse(BaseModel):
    patient_id: str
    timestamp: datetime
    risk_score: float
    risk_level: str  # LOW / WARNING / CRITICAL
    alert_triggered: bool
    top_features: List[FeatureExplanation]
    sofa_score: int
    news2_score: int
    inference_time_ms: float
    early_warning: EarlyWarningResult


class HealthResponse(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    status: str
    model_version: str
    model_type: str = "xgboost"
    winning_label: str = ""
    feature_count: int = 105
    model_auroc: float
    model_auprc: float = 0.0
    model_utility: float = 0.0
    optimal_threshold: float = 0.55
    ema_alpha: float = 1.0
    dataset: str = "PhysioNet/CinC Challenge 2019"
    ensemble_weights: Dict[str, float] = Field(default_factory=dict)
    model_benchmark: Dict[str, Any] = Field(default_factory=dict)
    cross_hospital: Dict[str, Any] = Field(default_factory=dict)
    uptime_seconds: float
