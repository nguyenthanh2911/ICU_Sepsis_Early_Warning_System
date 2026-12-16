"""Dashboard JSON REST API endpoints (FastAPI router replacing legacy Django web service).

Serves all 6 endpoints consumed by the React SPA (`frontend/src/api/client.ts`):
- GET  /api/patients/
- GET  /api/patients/{patient_id}/
- GET  /api/alerts/
- POST /api/alerts/{alert_id}/acknowledge/
- GET  /api/alert-count/
- GET  /api/system/health/
"""
from __future__ import annotations

import os
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional

import httpx
from fastapi import APIRouter, Body, HTTPException, Query
from sqlalchemy import Boolean, Column, DateTime, Float, Integer, JSON, String, desc
from sqlalchemy.orm import declarative_base

DashboardBase = declarative_base()


class PatientORM(DashboardBase):
    __tablename__ = "patients"

    patient_id = Column(String(64), primary_key=True)
    name = Column(String(100), nullable=False)
    age = Column(Integer, nullable=True)
    gender = Column(String(10), nullable=True)
    ward = Column(String(50), nullable=True)
    created_at = Column(DateTime(timezone=True), nullable=True)


class AlertORM(DashboardBase):
    __tablename__ = "alerts"

    id = Column(Integer, primary_key=True, autoincrement=True)
    alert_id = Column(String(36), unique=True, index=True, nullable=False)
    patient_id = Column(String(64), index=True, nullable=False)
    risk_score = Column(Float, nullable=False)
    risk_level = Column(String(16), nullable=False)
    top_features = Column(JSON, nullable=True)
    sofa_score = Column(Integer, nullable=False, default=0)
    news2_score = Column(Integer, nullable=False, default=0)
    alert_type = Column(String(32), nullable=False, default="sepsis")
    created_at = Column(DateTime(timezone=True), nullable=True)
    acknowledged = Column(Boolean, nullable=False, default=False)
    ack_by = Column(String(128), nullable=True)
    ack_at = Column(DateTime(timezone=True), nullable=True)


def _alert_service_base() -> str:
    raw = os.getenv("ALERT_SERVICE_URL", "http://alert_service:8002").rstrip("/")
    if raw.endswith("/alerts"):
        raw = raw[: -len("/alerts")]
    return raw


def _risk_badge(level: str, ew_level: str = "") -> str:
    lvl = (level or "").upper()
    if lvl == "CRITICAL":
        return "CRITICAL"
    if lvl == "WARNING" or (ew_level or "").upper() == "HIGH":
        return "WARNING"
    return "STABLE"


def _patient_room(patient_id: str, db_patient: Optional[PatientORM]) -> str:
    if db_patient and db_patient.ward:
        return str(db_patient.ward)
    digits = "".join(c for c in patient_id if c.isdigit())
    return f"ICU-{int(digits or '0') % 10:02d}"


def _iso(dt: Optional[datetime]) -> Optional[str]:
    return dt.isoformat() if dt is not None else None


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


def create_dashboard_router(
    session_factory: Callable[[], Any],
    prediction_orm: Any,
    predictor_getter: Callable[[], Any],
    health_provider: Callable[[], Dict[str, Any]],
) -> APIRouter:
    router = APIRouter(prefix="/api", tags=["dashboard"])

    @router.get("/patients/")
    def api_patients_list() -> Dict[str, Any]:
        db = session_factory()
        try:
            # Latest prediction per patient_id (uses DISTINCT ON on PostgreSQL)
            q = db.query(prediction_orm).order_by(
                prediction_orm.patient_id, desc(prediction_orm.timestamp)
            )
            bind = db.get_bind()
            if bind is not None and bind.dialect.name == "postgresql":
                latest_rows = q.distinct(prediction_orm.patient_id).all()
            else:
                seen: set[str] = set()
                latest_rows = []
                for row in q.all():
                    if row.patient_id not in seen:
                        seen.add(row.patient_id)
                        latest_rows.append(row)

            patient_db = {p.patient_id: p for p in db.query(PatientORM).all()}
            confirmed_pids = {
                r[0]
                for r in db.query(AlertORM.patient_id).filter(AlertORM.acknowledged.is_(True)).all()
            }
            pending_pids = {
                r[0]
                for r in db.query(AlertORM.patient_id).filter(AlertORM.acknowledged.is_(False)).all()
            }
            pending_alerts_count = (
                db.query(AlertORM).filter(AlertORM.acknowledged.is_(False)).count()
            )
            latest_pred = (
                db.query(prediction_orm.timestamp)
                .order_by(desc(prediction_orm.timestamp))
                .first()
            )

            patients: List[Dict[str, Any]] = []
            critical = 0
            warning = 0

            for row in latest_rows:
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
                        "timestamp": _iso(row.timestamp) or "",
                        "is_confirmed": row.patient_id in confirmed_pids and row.patient_id not in pending_pids,
                        "has_pending_alert": row.patient_id in pending_pids,
                    }
                )

            patients.sort(key=lambda p: (1 if p["is_confirmed"] else 0, -p["risk_score"]))
            total = len(patients)
            stable = max(total - critical - warning, 0)

            return {
                "summary": {
                    "total": total,
                    "critical": critical,
                    "warning": warning,
                    "stable": stable,
                    "pending_alerts": pending_alerts_count,
                },
                "latest_timestamp": _iso(latest_pred[0]) if latest_pred else None,
                "patients": patients,
            }
        finally:
            db.close()

    @router.get("/patients/{patient_id}/")
    def api_patient_detail(patient_id: str) -> Dict[str, Any]:
        db = session_factory()
        try:
            rows = (
                db.query(prediction_orm)
                .filter(prediction_orm.patient_id == patient_id)
                .order_by(desc(prediction_orm.timestamp))
                .limit(24)
                .all()
            )
            records = list(reversed(rows))
            if not records:
                raise HTTPException(status_code=404, detail="Không tìm thấy bệnh nhân")

            latest_pred = records[-1]
            patient_obj = (
                db.query(PatientORM).filter(PatientORM.patient_id == patient_id).first()
            )

            # Read in-memory predictor history cache directly (no network hop)
            ml_vitals: Dict[str, Any] = {}
            shap_features: List[Dict[str, Any]] = []
            ew_data: Optional[Dict[str, Any]] = None
            try:
                hist_cache = predictor_getter().get_history(patient_id) or {}
                ml_vitals = hist_cache.get("latest_vitals") or {}
                shap_features = hist_cache.get("top_features") or []
                ew_data = hist_cache.get("early_warning")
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
                last_alert = (
                    db.query(AlertORM)
                    .filter(AlertORM.patient_id == patient_id)
                    .order_by(desc(AlertORM.created_at))
                    .first()
                )
                if last_alert and isinstance(last_alert.top_features, list):
                    shap_features = last_alert.top_features[:5]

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
                db.query(AlertORM)
                .filter(AlertORM.patient_id == patient_id, AlertORM.acknowledged.is_(False))
                .order_by(desc(AlertORM.created_at))
                .first()
            )
            pending_alert = (
                {
                    "alert_id": str(pending_alert_obj.alert_id),
                    "risk_level": str(pending_alert_obj.risk_level).upper(),
                    "risk_score": float(pending_alert_obj.risk_score),
                    "alert_type": pending_alert_obj.alert_type,
                    "created_at": _iso(pending_alert_obj.created_at) or "",
                }
                if pending_alert_obj
                else None
            )

            history = [
                {
                    "timestamp": _iso(r.timestamp) or "",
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

            return {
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
                    "timestamp": _iso(latest_pred.timestamp) or "",
                },
                "vitals": vitals,
                "labs": labs,
                "early_warning": early_warning,
                "shap_features": shap_features,
                "pending_alert": pending_alert,
                "history": history,
            }
        finally:
            db.close()

    @router.get("/alerts/")
    async def api_alerts_list(
        status: str = Query(default="all"),
        limit: int = Query(default=100, ge=1, le=200),
    ) -> Dict[str, Any]:
        if status not in {"all", "pending", "confirmed"}:
            status = "all"

        alert_base = _alert_service_base()
        alerts: List[Dict[str, Any]] = []
        stats: Dict[str, Any] = {
            "total_today": 0,
            "critical_today": 0,
            "warning_today": 0,
            "avg_response_time_minutes": 0.0,
        }

        async with httpx.AsyncClient(timeout=4.0) as client:
            try:
                params: Dict[str, Any] = {"limit": limit}
                if status != "all":
                    params["status"] = status
                resp = await client.get(f"{alert_base}/alerts", params=params)
                if resp.status_code == 200:
                    alerts = resp.json()
            except Exception:
                alerts = []

            try:
                r_stats = await client.get(f"{alert_base}/alerts/stats")
                if r_stats.status_code == 200:
                    stats = r_stats.json()
            except Exception:
                pass

        db = session_factory()
        try:
            patient_db = {p.patient_id: p for p in db.query(PatientORM).all()}

            if not alerts:
                q = db.query(AlertORM)
                if status == "pending":
                    q = q.filter(AlertORM.acknowledged.is_(False))
                elif status == "confirmed":
                    q = q.filter(AlertORM.acknowledged.is_(True))
                for a in q.order_by(desc(AlertORM.created_at)).limit(limit).all():
                    alerts.append(
                        {
                            "alert_id": str(a.alert_id),
                            "patient_id": a.patient_id,
                            "risk_score": float(a.risk_score),
                            "risk_level": str(a.risk_level or "").upper(),
                            "alert_type": a.alert_type or "sepsis",
                            "sofa_score": int(a.sofa_score),
                            "news2_score": int(a.news2_score),
                            "created_at": _iso(a.created_at) or "",
                            "acknowledged": bool(a.acknowledged),
                            "ack_by": a.ack_by,
                            "ack_at": _iso(a.ack_at),
                        }
                    )

            alert_ids = [str(a["alert_id"]) for a in alerts]
            db_alert_map = (
                {
                    str(a.alert_id): a
                    for a in db.query(AlertORM).filter(AlertORM.alert_id.in_(alert_ids)).all()
                }
                if alert_ids
                else {}
            )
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

            pending_count = db.query(AlertORM).filter(AlertORM.acknowledged.is_(False)).count()
            return {
                "status": status,
                "pending_count": pending_count,
                "stats": stats,
                "alerts": alerts,
            }
        finally:
            db.close()

    @router.post("/alerts/{alert_id}/acknowledge/")
    async def api_acknowledge_alert(
        alert_id: str,
        payload: Optional[Dict[str, Any]] = Body(default=None),
    ) -> Dict[str, Any]:
        ack_by = "Bác sĩ trực ICU"
        if isinstance(payload, dict) and payload.get("ack_by"):
            ack_by = str(payload["ack_by"]).strip()

        alert_base = _alert_service_base()
        service_resp: Optional[Dict[str, Any]] = None
        async with httpx.AsyncClient(timeout=4.0) as client:
            try:
                r = await client.patch(
                    f"{alert_base}/alerts/{alert_id}/acknowledge",
                    json={"ack_by": ack_by},
                )
                if r.status_code == 200:
                    service_resp = r.json()
            except Exception:
                pass

        now = datetime.now(timezone.utc)
        db = session_factory()
        try:
            updated = (
                db.query(AlertORM)
                .filter(AlertORM.alert_id == alert_id)
                .update({"acknowledged": True, "ack_by": ack_by, "ack_at": now})
            )
            db.commit()
        finally:
            db.close()

        if not updated and service_resp is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy cảnh báo")

        return {
            "ok": True,
            "alert_id": alert_id,
            "acknowledged": True,
            "ack_by": ack_by,
            "ack_at": (service_resp or {}).get("ack_at") or now.isoformat(),
        }

    @router.get("/alert-count/")
    def api_alert_count() -> Dict[str, int]:
        db = session_factory()
        try:
            return {
                "pending": db.query(AlertORM).filter(AlertORM.acknowledged.is_(False)).count()
            }
        finally:
            db.close()

    @router.get("/system/health/")
    async def api_system_health() -> Dict[str, Any]:
        ml_health = health_provider()
        alert_health: Dict[str, Any] = {"status": "offline"}
        alert_stats: Dict[str, Any] = {
            "total_today": 0,
            "critical_today": 0,
            "warning_today": 0,
            "avg_response_time_minutes": 0.0,
        }

        alert_base = _alert_service_base()
        async with httpx.AsyncClient(timeout=2.5) as client:
            try:
                r1 = await client.get(f"{alert_base}/health")
                if r1.status_code == 200:
                    alert_health = r1.json()
                r2 = await client.get(f"{alert_base}/alerts/stats")
                if r2.status_code == 200:
                    alert_stats = r2.json()
            except Exception:
                pass

        db = session_factory()
        try:
            latest_pred = (
                db.query(prediction_orm.timestamp)
                .order_by(desc(prediction_orm.timestamp))
                .first()
            )
            return {
                "ml_service": ml_health,
                "alert_service": alert_health,
                "alert_stats": alert_stats,
                "database": {
                    "status": "ok",
                    "patients_count": db.query(PatientORM).count(),
                    "predictions_count": db.query(prediction_orm).count(),
                    "alerts_count": db.query(AlertORM).count(),
                    "pending_alerts_count": (
                        db.query(AlertORM).filter(AlertORM.acknowledged.is_(False)).count()
                    ),
                    "latest_prediction_at": _iso(latest_pred[0]) if latest_pred else None,
                },
            }
        finally:
            db.close()

    return router
