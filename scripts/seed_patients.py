from __future__ import annotations

import csv
import os
import random
from pathlib import Path
from typing import Dict, List, Tuple

import psycopg2
from dotenv import load_dotenv

PATIENTS: List[Tuple[str, str]] = [
    ("Nguyễn Văn An", "M"),
    ("Trần Thị Bình", "F"),
    ("Lê Văn Cường", "M"),
    ("Phạm Thị Dung", "F"),
    ("Hoàng Văn Đức", "M"),
    ("Vũ Thị Hạnh", "F"),
    ("Đặng Văn Hùng", "M"),
    ("Bùi Thị Lan", "F"),
    ("Ngô Văn Minh", "M"),
    ("Đỗ Thị Nga", "F"),
    ("Hồ Văn Phúc", "M"),
    ("Dương Thị Quỳnh", "F"),
    ("Lý Văn Sơn", "M"),
    ("Mai Thị Trang", "F"),
    ("Đinh Văn Tuấn", "M"),
    ("Chu Thị Vân", "F"),
    ("Tạ Văn Xuyên", "M"),
    ("Ninh Thị Yến", "F"),
    ("Cao Văn Khoa", "M"),
    ("Hà Thị Liên", "F"),
]

DEMO_COHORT_PATH = Path(__file__).resolve().parent.parent / "data" / "processed" / "physionet_demo_cohort.csv"


def _conn_params_from_env() -> dict:
    return {
        "host": os.getenv("POSTGRES_HOST", "localhost"),
        "port": int(os.getenv("POSTGRES_PORT", "5432")),
        "user": os.getenv("POSTGRES_USER", "sepsis_user"),
        "password": os.getenv("POSTGRES_PASSWORD", "sepsis_pass"),
        "dbname": os.getenv("POSTGRES_DB", "sepsis_db"),
    }


def _load_physionet_demographics() -> Dict[str, Tuple[int, str, str]]:
    """Read real age, gender, and ward (ICU-1 for setA, ICU-2 for setB) from demo cohort."""
    demo: Dict[str, Tuple[int, str, str]] = {}
    if not DEMO_COHORT_PATH.exists():
        return demo

    with open(DEMO_COHORT_PATH, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            pid = row.get("patient_id", "")
            if not pid or pid in demo:
                continue
            try:
                age = int(round(float(row.get("age") or 60)))
            except ValueError:
                age = 60
            gender = "M" if str(row.get("gender", "1")).startswith("1") else "F"
            ward = "ICU-1" if row.get("hospital") == "training_setA" else "ICU-2"
            demo[pid] = (age, gender, ward)
    return demo


def main() -> None:
    load_dotenv()
    params = _conn_params_from_env()
    real_demo = _load_physionet_demographics()

    male_names = [n for n, g in PATIENTS if g == "M"]
    female_names = [n for n, g in PATIENTS if g == "F"]
    m_idx = 0
    f_idx = 0

    patients: List[Tuple[str, str, int, str, str]] = []
    for i in range(20):
        pid = f"P{i + 1:03d}"
        if pid in real_demo:
            age, gender, ward = real_demo[pid]
            if gender == "M":
                name = male_names[m_idx % len(male_names)]
                m_idx += 1
            else:
                name = female_names[f_idx % len(female_names)]
                f_idx += 1
        else:
            name, gender = PATIENTS[i % len(PATIENTS)]
            age = random.randint(45, 80)
            ward = "ICU-1" if i < 10 else "ICU-2"
        patients.append((pid, name, age, gender, ward))

    with psycopg2.connect(**params) as conn:
        with conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO patients (patient_id, name, age, gender, ward)
                VALUES (%s, %s, %s, %s, %s)
                ON CONFLICT (patient_id) DO UPDATE SET
                  name = EXCLUDED.name,
                  age = EXCLUDED.age,
                  gender = EXCLUDED.gender,
                  ward = EXCLUDED.ward
                """,
                patients,
            )
        conn.commit()

    src = "PhysioNet 2019 hold-out demographics" if real_demo else "default seed"
    print(f"Seeded 20 patients (P001..P020) using {src}")


if __name__ == "__main__":
    main()
