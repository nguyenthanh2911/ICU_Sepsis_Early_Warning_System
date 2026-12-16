#!/usr/bin/env python3
"""CI-only: generate PhysioNet-schema reference parquet + drifted vital_records for retrain flow."""
import os
import numpy as np
import pandas as pd
from sqlalchemy import create_engine, text

os.makedirs("data/processed", exist_ok=True)
np.random.seed(42)
n = 1000

ref_data = {
    "patient_id": [f"P{i:04d}" for i in range(1, n + 1)],
    "hour": np.arange(n) % 24,
    "heart_rate": np.random.normal(82, 15, n).clip(40, 160),
    "systolic_bp": np.random.normal(122, 18, n).clip(70, 185),
    "diastolic_bp": np.random.normal(64, 12, n).clip(35, 110),
    "map": np.random.normal(82, 14, n).clip(45, 135),
    "temperature": np.random.normal(37.0, 0.7, n).clip(35.0, 40.5),
    "spo2": np.random.normal(97, 2.5, n).clip(82, 100),
    "respiratory_rate": np.random.normal(18, 4.5, n).clip(8, 40),
    "lactate": np.random.exponential(1.4, n).clip(0.3, 12),
    "wbc": np.random.normal(10, 4, n).clip(1, 35),
    "creatinine": np.random.exponential(1.1, n).clip(0.3, 10),
    "bilirubin": np.random.exponential(0.8, n).clip(0.1, 20),
    "platelet": np.random.normal(220, 80, n).clip(20, 600),
    "bun": np.random.normal(20, 10, n).clip(4, 100),
    "glucose": np.random.normal(130, 35, n).clip(50, 400),
    "potassium": np.random.normal(4.1, 0.5, n).clip(2.5, 6.5),
    "hgb": np.random.normal(11.0, 1.8, n).clip(5.0, 18.0),
    "hct": np.random.normal(33.0, 5.0, n).clip(16.0, 54.0),
}
df = pd.DataFrame(ref_data)
df.to_parquet("data/processed/features_train.parquet", index=False)
print(f"Created data/processed/features_train.parquet — {len(df)} rows, {len(df.columns)} cols")

DB_URL = os.getenv("DATABASE_URL") or "postgresql+psycopg2://sepsis_user:sepsis_pass@localhost:5432/sepsis_db"
engine = create_engine(DB_URL)

with engine.connect() as conn:
    conn.execute(text("""
        CREATE TABLE IF NOT EXISTS vital_records (
            id SERIAL PRIMARY KEY,
            patient_id VARCHAR(16) NOT NULL,
            timestamp TIMESTAMPTZ NOT NULL,
            heart_rate FLOAT, systolic_bp FLOAT, diastolic_bp FLOAT, map FLOAT,
            temperature FLOAT, spo2 FLOAT, respiratory_rate FLOAT,
            lactate FLOAT, wbc FLOAT, creatinine FLOAT,
            bilirubin FLOAT, platelet FLOAT,
            bun FLOAT, glucose FLOAT, potassium FLOAT, hgb FLOAT, hct FLOAT
        )
    """))
    conn.commit()

np.random.seed(123)
now = pd.Timestamp.now("UTC")
rows = [
    {
        "patient_id": f"P{(i % 20) + 1:04d}",
        "timestamp": (now - pd.Timedelta(minutes=5 * i)).isoformat(),
        "heart_rate": float(np.clip(np.random.normal(115, 15), 40, 180)),
        "systolic_bp": float(np.clip(np.random.normal(88, 14), 60, 180)),
        "diastolic_bp": float(np.clip(np.random.normal(52, 10), 30, 110)),
        "map": float(np.clip(np.random.normal(63, 10), 40, 120)),
        "temperature": float(np.clip(np.random.normal(38.9, 0.5), 35.0, 41.0)),
        "spo2": float(np.clip(np.random.normal(89, 4), 75, 100)),
        "respiratory_rate": float(np.clip(np.random.normal(28, 5), 8, 45)),
        "lactate": float(np.clip(np.random.exponential(4.2), 0.5, 14)),
        "wbc": float(np.clip(np.random.normal(19, 5), 1, 40)),
        "creatinine": float(np.clip(np.random.exponential(3.0), 0.4, 12)),
        "bilirubin": float(np.clip(np.random.exponential(2.5), 0.2, 20)),
        "platelet": float(np.clip(np.random.normal(110, 45), 15, 500)),
        "bun": float(np.clip(np.random.normal(45, 15), 5, 140)),
        "glucose": float(np.clip(np.random.normal(210, 45), 60, 450)),
        "potassium": float(np.clip(np.random.normal(5.1, 0.6), 2.5, 7.5)),
        "hgb": float(np.clip(np.random.normal(8.8, 1.4), 5.0, 16.0)),
        "hct": float(np.clip(np.random.normal(26.5, 4.0), 15.0, 48.0)),
    }
    for i in range(200)
]
pd.DataFrame(rows).to_sql("vital_records", engine, if_exists="append", index=False, method="multi")
print(f"Seeded {len(rows)} drifted PhysioNet-schema vital_records")
