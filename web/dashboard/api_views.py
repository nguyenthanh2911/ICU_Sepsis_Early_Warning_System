from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

import httpx
from django.conf import settings
from django.db.models import QuerySet
from django.http import HttpRequest, JsonResponse
from django.utils import timezone as dj_tz
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_GET, require_POST

from .models import Alert, Patient, Prediction


def _risk_badge(level: str, ew_level: str = "") -> str:
    lvl = (level or "").upper()
    if lvl == "CRITICAL":
        return "CRITICAL"
    if lvl == "WARNING" or (ew_level or "").upper() == "HIGH":
        return "WARNING"
    return "STABLE"


def _alert_service_base() -> str:
    raw = getattr(settings, "ALERT_SERVICE_URL", "http://localhost:8002").rstrip("/")
    if raw.endswith("/alerts"):
        raw = raw[: -len("/alerts")]
    return raw


def _ml_service_base() -> str:
    return getattr(settings, "ML_SERVICE_URL", "http://localhost:8001").rstrip("/")


def _fallback_contributing_factors(vitals: Dict[str, Any], labs: Dict[str, Any]) -> List[str]:
    factors: List[str] = []
    lac = labs.get("lactate")
    if lac is not None and lac >= 2.0:
        factors.append(f"Lactate cao ({lac:.1f} mmol/L)")
    spo2 = vitals.get("spo2")
    if spo2 is not None and spo2 <= 95:
        factors.append(f"SpO2 thấp ({spo2:.1f}%)")
    hr = vitals.get("heart_rate")
    if hr is not None and hr >= 100:
        factors.append(f"Nhịp tim cao ({hr:.0f} bpm)")
    sbp = vitals.get("systolic_bp")
    if sbp is not None and sbp <= 100:
        factors.append(f"Huyết áp thấp ({sbp:.0f} mmHg)")
    temp = vitals.get("temperature")
    if temp is not None and temp >= 38.3:
        factors.append(f"Sốt cao ({temp:.1f}°C)")
    rr = vitals.get("respiratory_rate")
    if rr is not None and rr >= 20:
        factors.append(f"Nhịp thở tăng ({rr:.0f} lần/phút)")
    wbc = labs.get("wbc")
    if wbc is not None and wbc >= 12:
        factors.append(f"Bạch cầu tăng ({wbc:.1f} K/μL)")
    return factors[:5]


def _patient_room(patient_id: str, db_patient: Optional[Patient]) -> str:
    if db_patient and db_patient.ward:
        return db_patient.ward
    digits = "".join(c for c in patient_id if c.isdigit())
    return f"ICU-{int(digits or '0') % 10:02d}"


@require_GET
def api_patients_list(request: HttpRequest) -> JsonResponse:
    latest: QuerySet[Prediction] = (
        Prediction.objects.order_by("patient_id", "-timestamp").distinct("patient_id")
    )
    patient_db: Dict[str, Patient] = {p.patient_id: p for p in Patient.objects.all()}

    confirmed_pids = set(
        Alert.objects.filter(acknowledged=True).values_list("patient_id", flat=True)
    )
    pending_pids = set(
        Alert.objects.filter(acknowledged=False).values_list("patient_id", flat=True)
    )

    patients: List[Dict[str, Any]] = []
    critical = 0
    warning = 0

    for row in latest:
        ew_level = (row.early_warning_level or "LOW").upper()
        badge = _risk_badge(row.risk_level, ew_level)
        if badge == "CRITICAL":
            critical += 1
        elif badge == "WARNING":
            warning += 1

        db_patient = patient_db.get(row.patient_id)
        patients.append(
            {
                "patient_id": row.patient_id,
                "name": db_patient.name if db_patient else f"Bệnh nhân {row.patient_id}",
                "age": db_patient.age if db_patient else None,
                "gender": (db_patient.gender or "").upper() if db_patient else "",
                "room": _patient_room(row.patient_id, db_patient),
                "risk_score": float(row.risk_score),
                "risk_level": badge,
                "sofa_score": int(row.sofa_score),
                "news2_score": int(row.news2_score),
                "early_warning_probability": float(row.early_warning_probability or 0.0),
                "early_warning_level": ew_level,
                "vitals": {
                    "heart_rate": row.heart_rate,
                    "systolic_bp": row.systolic_bp,
                    "diastolic_bp": row.diastolic_bp,
                    "map": row.map,
                    "temperature": row.temperature,
                    "spo2": row.spo2,
                    "respiratory_rate": row.respiratory_rate,
                },
                "timestamp": row.timestamp.isoformat(),
                "is_confirmed": row.patient_id in confirmed_pids and row.patient_id not in pending_pids,
                "has_pending_alert": row.patient_id in pending_pids,
            }
        )

    patients.sort(key=lambda p: (1 if p["is_confirmed"] else 0, -p["risk_score"]))

    total = len(patients)
    stable = max(total - critical - warning, 0)
    latest_pred = Prediction.objects.order_by("-timestamp").values("timestamp").first()

    return JsonResponse(
        {
            "summary": {
                "total": total,
                "critical": critical,
                "warning": warning,
                "stable": stable,
                "pending_alerts": Alert.objects.filter(acknowledged=False).count(),
            },
            "latest_timestamp": latest_pred["timestamp"].isoformat() if latest_pred else None,
            "patients": patients,
        }
    )


@require_GET
def api_patient_detail(request: HttpRequest, patient_id: str) -> JsonResponse:
    qs = Prediction.objects.filter(patient_id=patient_id).order_by("-timestamp")[:24]
    records = list(reversed(list(qs)))
    if not records:
        return JsonResponse({"detail": "Không tìm thấy bệnh nhân"}, status=404)

    latest_pred = records[-1]
    patient_obj = Patient.objects.filter(patient_id=patient_id).first()

    # Single call to ML service history cache (best-effort)
    ml_vitals: Dict[str, Any] = {}
    shap_features: List[Dict[str, Any]] = []
    ew_data: Optional[Dict[str, Any]] = None

    try:
        with httpx.Client(timeout=2.5) as client:
            resp = client.get(f"{_ml_service_base()}/vitals/{patient_id}/history")
            if resp.status_code == 200:
                payload = resp.json()
                ml_vitals = payload.get("latest_vitals") or {}
                shap_features = payload.get("top_features") or []
                ew_data = payload.get("early_warning")
    except Exception:
        pass

    def _latest_non_null(attr: str) -> Any:
        val = ml_vitals.get(attr)
        if val is not None:
            return val
        for r in reversed(records):
            v = getattr(r, attr, None)
            if v is not None:
                return v
        return None

    vitals = {
        "heart_rate": _latest_non_null("heart_rate"),
        "systolic_bp": _latest_non_null("systolic_bp"),
        "diastolic_bp": _latest_non_null("diastolic_bp"),
        "map": _latest_non_null("map"),
        "temperature": _latest_non_null("temperature"),
        "spo2": _latest_non_null("spo2"),
        "respiratory_rate": _latest_non_null("respiratory_rate"),
    }
    labs = {
        "lactate": _latest_non_null("lactate"),
        "wbc": _latest_non_null("wbc"),
        "creatinine": _latest_non_null("creatinine"),
        "bilirubin": _latest_non_null("bilirubin"),
        "platelet": _latest_non_null("platelet"),
        "bun": _latest_non_null("bun"),
        "glucose": _latest_non_null("glucose"),
        "potassium": _latest_non_null("potassium"),
        "hgb": _latest_non_null("hgb"),
        "hct": _latest_non_null("hct"),
    }

    if not shap_features:
        alert = Alert.objects.filter(patient_id=patient_id).order_by("-created_at").first()
        if alert and isinstance(alert.top_features, list):
            shap_features = alert.top_features[:5]

    if ew_data:
        early_warning = {
            "early_warning_probability": float(ew_data.get("early_warning_probability", 0.0)),
            "early_warning_level": str(ew_data.get("early_warning_level", "LOW")).upper(),
            "trend_score": float(ew_data.get("trend_score", 0.0)),
            "rate_of_change_score": float(ew_data.get("rate_of_change_score", 0.0)),
            "threshold_score": float(ew_data.get("threshold_score", 0.0)),
            "contributing_factors": list(ew_data.get("contributing_factors") or []),
            "time_window_minutes": int(ew_data.get("time_window_minutes", 360)),
        }
    else:
        early_warning = {
            "early_warning_probability": float(latest_pred.early_warning_probability or 0.0),
            "early_warning_level": str(latest_pred.early_warning_level or "LOW").upper(),
            "trend_score": float(latest_pred.trend_score or 0.0),
            "rate_of_change_score": float(latest_pred.rate_of_change_score or 0.0),
            "threshold_score": float(latest_pred.threshold_score or 0.0),
            "contributing_factors": _fallback_contributing_factors(vitals, labs),
            "time_window_minutes": 360,
        }

    pending_alert_obj = (
        Alert.objects.filter(patient_id=patient_id, acknowledged=False)
        .order_by("-created_at")
        .first()
    )
    pending_alert = (
        {
            "alert_id": str(pending_alert_obj.alert_id),
            "risk_level": str(pending_alert_obj.risk_level).upper(),
            "risk_score": float(pending_alert_obj.risk_score),
            "alert_type": pending_alert_obj.alert_type,
            "created_at": pending_alert_obj.created_at.isoformat(),
        }
        if pending_alert_obj
        else None
    )

    history = [
        {
            "timestamp": r.timestamp.isoformat(),
            "risk_score": float(r.risk_score),
            "risk_level": _risk_badge(r.risk_level, r.early_warning_level or ""),
            "sofa_score": int(r.sofa_score),
            "news2_score": int(r.news2_score),
            "heart_rate": r.heart_rate,
            "systolic_bp": r.systolic_bp,
            "diastolic_bp": r.diastolic_bp,
            "temperature": r.temperature,
            "spo2": r.spo2,
            "respiratory_rate": r.respiratory_rate,
            "lactate": r.lactate,
        }
        for r in records
    ]

    return JsonResponse(
        {
            "patient": {
                "patient_id": patient_id,
                "name": patient_obj.name if patient_obj else f"Bệnh nhân {patient_id}",
                "age": patient_obj.age if patient_obj else None,
                "gender": (patient_obj.gender or "").upper() if patient_obj else "",
                "room": _patient_room(patient_id, patient_obj),
            },
            "latest": {
                "risk_score": float(latest_pred.risk_score),
                "risk_level": _risk_badge(
                    latest_pred.risk_level, latest_pred.early_warning_level or ""
                ),
                "sofa_score": int(latest_pred.sofa_score),
                "news2_score": int(latest_pred.news2_score),
                "inference_time_ms": float(latest_pred.inference_time_ms),
                "timestamp": latest_pred.timestamp.isoformat(),
            },
            "vitals": vitals,
            "labs": labs,
            "early_warning": early_warning,
            "shap_features": shap_features,
            "pending_alert": pending_alert,
            "history": history,
        }
    )


@require_GET
def api_alerts_list(request: HttpRequest) -> JsonResponse:
    status = request.GET.get("status", "all")
    if status not in {"all", "pending", "confirmed"}:
        status = "all"

    try:
        limit = max(1, min(int(request.GET.get("limit", "100")), 200))
    except ValueError:
        limit = 100

    alert_base = _alert_service_base()
    patient_db: Dict[str, Patient] = {p.patient_id: p for p in Patient.objects.all()}

    alerts: List[Dict[str, Any]] = []
    try:
        params: Dict[str, Any] = {"limit": limit}
        if status != "all":
            params["status"] = status
        with httpx.Client(timeout=4.0) as client:
            resp = client.get(f"{alert_base}/alerts", params=params)
            if resp.status_code == 200:
                alerts = resp.json()
    except Exception:
        alerts = []

    if not alerts:
        qs = Alert.objects.all()
        if status == "pending":
            qs = qs.filter(acknowledged=False)
        elif status == "confirmed":
            qs = qs.filter(acknowledged=True)
        for a in qs.order_by("-created_at")[:limit]:
            alerts.append(
                {
                    "alert_id": str(a.alert_id),
                    "patient_id": a.patient_id,
                    "risk_score": float(a.risk_score),
                    "risk_level": str(a.risk_level or "").upper(),
                    "alert_type": a.alert_type or "sepsis",
                    "sofa_score": int(a.sofa_score),
                    "news2_score": int(a.news2_score),
                    "created_at": a.created_at.isoformat() if a.created_at else "",
                    "acknowledged": bool(a.acknowledged),
                    "ack_by": a.ack_by,
                    "ack_at": a.ack_at.isoformat() if a.ack_at else None,
                }
            )

    # Enrich with patient metadata and SOFA/NEWS2 from DB when omitted
    alert_ids = [str(a["alert_id"]) for a in alerts]
    db_alert_map = {
        str(a.alert_id): a for a in Alert.objects.filter(alert_id__in=alert_ids)
    }
    for a in alerts:
        pid = a.get("patient_id", "")
        p_obj = patient_db.get(pid)
        db_a = db_alert_map.get(str(a["alert_id"]))
        a["risk_level"] = str(a.get("risk_level", "")).upper()
        a["patient_name"] = p_obj.name if p_obj else f"Bệnh nhân {pid}"
        a["room"] = _patient_room(pid, p_obj)
        if db_a:
            a.setdefault("sofa_score", int(db_a.sofa_score))
            a.setdefault("news2_score", int(db_a.news2_score))

    stats: Dict[str, Any] = {
        "total_today": 0,
        "critical_today": 0,
        "warning_today": 0,
        "avg_response_time_minutes": 0.0,
    }
    try:
        with httpx.Client(timeout=3.0) as client:
            r = client.get(f"{alert_base}/alerts/stats")
            if r.status_code == 200:
                stats = r.json()
    except Exception:
        pass

    return JsonResponse(
        {
            "status": status,
            "pending_count": Alert.objects.filter(acknowledged=False).count(),
            "stats": stats,
            "alerts": alerts,
        }
    )


@csrf_exempt
@require_POST
def api_acknowledge_alert(request: HttpRequest, alert_id: str) -> JsonResponse:
    ack_by = "Bác sĩ trực ICU"
    try:
        if request.body:
            body = json.loads(request.body.decode("utf-8"))
            if isinstance(body, dict) and body.get("ack_by"):
                ack_by = str(body["ack_by"]).strip()
    except Exception:
        pass

    alert_base = _alert_service_base()
    service_resp: Optional[Dict[str, Any]] = None
    try:
        with httpx.Client(timeout=4.0) as client:
            r = client.patch(
                f"{alert_base}/alerts/{alert_id}/acknowledge",
                json={"ack_by": ack_by},
            )
            if r.status_code == 200:
                service_resp = r.json()
    except Exception:
        pass

    now = dj_tz.now()
    updated = Alert.objects.filter(alert_id=alert_id).update(
        acknowledged=True,
        ack_by=ack_by,
        ack_at=now,
    )
    if not updated and service_resp is None:
        return JsonResponse({"detail": "Không tìm thấy cảnh báo"}, status=404)

    return JsonResponse(
        {
            "ok": True,
            "alert_id": alert_id,
            "acknowledged": True,
            "ack_by": ack_by,
            "ack_at": (service_resp or {}).get("ack_at") or now.isoformat(),
        }
    )


@require_GET
def api_alert_count(request: HttpRequest) -> JsonResponse:
    """Trả về số alert đang chờ xử lý."""
    return JsonResponse({"pending": Alert.objects.filter(acknowledged=False).count()})


@require_GET
def api_health(request: HttpRequest) -> JsonResponse:
    """Healthcheck cho Django API backend."""
    return JsonResponse({"status": "ok"})


@require_GET
def api_system_health(request: HttpRequest) -> JsonResponse:
    ml_health: Dict[str, Any] = {"status": "offline"}
    alert_health: Dict[str, Any] = {"status": "offline"}
    alert_stats: Dict[str, Any] = {
        "total_today": 0,
        "critical_today": 0,
        "warning_today": 0,
        "avg_response_time_minutes": 0.0,
    }

    try:
        with httpx.Client(timeout=2.5) as client:
            r = client.get(f"{_ml_service_base()}/health")
            if r.status_code == 200:
                ml_health = r.json()
    except Exception:
        pass

    try:
        with httpx.Client(timeout=2.5) as client:
            r1 = client.get(f"{_alert_service_base()}/health")
            if r1.status_code == 200:
                alert_health = r1.json()
            r2 = client.get(f"{_alert_service_base()}/alerts/stats")
            if r2.status_code == 200:
                alert_stats = r2.json()
    except Exception:
        pass

    latest_pred = Prediction.objects.order_by("-timestamp").values("timestamp").first()

    return JsonResponse(
        {
            "ml_service": ml_health,
            "alert_service": alert_health,
            "alert_stats": alert_stats,
            "database": {
                "status": "ok",
                "patients_count": Patient.objects.count(),
                "predictions_count": Prediction.objects.count(),
                "alerts_count": Alert.objects.count(),
                "pending_alerts_count": Alert.objects.filter(acknowledged=False).count(),
                "latest_prediction_at": (
                    latest_pred["timestamp"].isoformat() if latest_pred else None
                ),
            },
        }
    )
