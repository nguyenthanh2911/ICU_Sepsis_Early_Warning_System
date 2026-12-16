#!/usr/bin/env python3
"""ICU Realtime Simulation — PhysioNet Challenge 2019 Hold-out Cohort + Synthetic Fallback.

Mặc định phát dữ liệu của 20 bệnh nhân thật từ tập test hold-out
(`data/processed/physionet_demo_cohort.csv`, không xuất hiện trong tập train).
Nếu không có file CSV (ví dụ môi trường CI/demo nhẹ), tự động fallback sang
`ICUSepsisGenerator` sinh dữ liệu theo schema PhysioNet 2019.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import csv
import math
import os
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import httpx

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DEMO_FILE = ROOT_DIR / "data" / "processed" / "physionet_demo_cohort.csv"
DEFAULT_ML_URL = os.getenv("ML_SERVICE_URL", "http://ml_service:8001").rstrip("/") + "/vitals"

NUMERIC_FIELDS = [
    "heart_rate", "systolic_bp", "diastolic_bp", "map",
    "temperature", "spo2", "respiratory_rate",
    "lactate", "wbc", "creatinine", "bilirubin", "platelet",
    "bun", "glucose", "potassium", "hgb", "hct",
    "fio2", "ph", "paco2", "calcium", "magnesium", "phosphate", "ast", "ptt",
    "age", "gender", "hosp_adm_time", "unit1", "unit2",
]


def _clean_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return None


def send_patient(ml_url: str, pid: str, vitals: Dict[str, Any], real_timestamp: str) -> str:
    payload: Dict[str, Any] = {"patient_id": pid, "timestamp": real_timestamp, **vitals}
    try:
        with httpx.Client(timeout=8.0) as c:
            r = c.post(ml_url, json=payload)
            if r.status_code == 200:
                d = r.json()
                ew = d.get("early_warning", {})
                return (
                    f"{pid:5s} | {d.get('risk_level', '?'):8s} "
                    f"score={d.get('risk_score', 0):.3f} "
                    f"SOFA={d.get('sofa_score', 0):2d} "
                    f"EW={ew.get('early_warning_level', '?')}({ew.get('early_warning_probability', 0)*100:.0f}%)"
                )
            return f"{pid:5s} | HTTP {r.status_code}"
    except Exception as e:
        return f"{pid:5s} | ERROR: {e}"


def send_all(patients_data: List[Dict[str, Any]], step: int, ml_url: str = DEFAULT_ML_URL) -> None:
    _ = step
    real_timestamp = datetime.now(timezone.utc).isoformat()
    with concurrent.futures.ThreadPoolExecutor(max_workers=20) as ex:
        futs = []
        for row in patients_data:
            pid = str(row["patient_id"])
            if pid.startswith("P") and len(pid) > 4 and pid[1:].isdigit():
                pid = f"P{int(pid[1:]):03d}"

            vitals: Dict[str, float] = {}
            for k in NUMERIC_FIELDS:
                val = _clean_float(row.get(k))
                if val is not None:
                    vitals[k] = val
            futs.append(ex.submit(send_patient, ml_url, pid, vitals, real_timestamp))

        for f in concurrent.futures.as_completed(futs):
            print(" ", f.result())


def _load_grouped_rows(data_file: Path) -> Dict[int, List[Dict[str, Any]]]:
    grouped: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    with open(data_file, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            time_raw = row.get("hour", row.get("timestamp"))
            if time_raw is None or time_raw == "":
                continue
            try:
                grouped[int(float(time_raw))].append(row)
            except ValueError:
                continue
    return grouped


def _build_synthetic_grouped(n_patients: int = 20, hours: int = 24) -> Dict[int, List[Dict[str, Any]]]:
    from data_pipeline.data_generator import ICUSepsisGenerator

    gen = ICUSepsisGenerator(n_patients=n_patients, hours=hours, interval_minutes=60)
    df = gen.generate_dataframe()
    df["hour"] = df.groupby("patient_id").cumcount()
    grouped: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for rec in df.to_dict("records"):
        grouped[int(rec["hour"])].append(rec)
    return grouped


def main() -> None:
    parser = argparse.ArgumentParser(description="ICU Realtime Simulator (PhysioNet 2019 hold-out + synthetic fallback)")
    parser.add_argument("--source", choices=["auto", "physionet", "synthetic"], default="auto")
    parser.add_argument("--file", type=Path, default=DEFAULT_DEMO_FILE)
    parser.add_argument("--interval", type=float, default=10.0, help="Số giây nghỉ giữa mỗi giờ mô phỏng")
    parser.add_argument("--max-steps", type=int, default=0, help="Giới hạn số bước (0 = chạy hết)")
    parser.add_argument("--ml-url", type=str, default=DEFAULT_ML_URL)
    args = parser.parse_args()

    use_physionet = (args.source == "physionet") or (args.source == "auto" and args.file.exists())
    if use_physionet and args.file.exists():
        print("=" * 68)
        print(f" Streaming REAL PhysioNet 2019 Hold-Out Cohort: {args.file.name}")
        data_by_hour = _load_grouped_rows(args.file)
    else:
        print("=" * 68)
        print(" Hold-out CSV not found / synthetic selected → Using PhysioNet-schema Synthetic Generator")
        data_by_hour = _build_synthetic_grouped(n_patients=20, hours=24)

    hours = sorted(data_by_hour.keys())
    if args.max_steps > 0:
        hours = hours[: args.max_steps]

    total_steps = len(hours)
    print(f" Steps: {total_steps} hours | Interval: {args.interval}s | Target: {args.ml_url}")
    print("=" * 68)

    for i, hr in enumerate(hours):
        batch = data_by_hour[hr]
        print(f"\n[Step {i + 1:03d}/{total_steps} | ICU Hour: {hr}h | {len(batch)} patients | {datetime.now().strftime('%H:%M:%S')}]")
        send_all(batch, hr, ml_url=args.ml_url)
        if i < total_steps - 1:
            time.sleep(args.interval)

    print("\nSimulation complete.")


if __name__ == "__main__":
    main()
