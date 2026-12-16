"""Loader and patient-stratified splitter for PhysioNet/CinC Challenge 2019 (.psv).

Reads training_setA and training_setB in parallel, maps columns to canonical schema,
splits strictly by patient_id (stratified by hospital + sepsis outcome), and exports:
- data/processed/physionet_train.parquet
- data/processed/physionet_val.parquet
- data/processed/physionet_test.parquet
- data/processed/features_train.parquet (reference sample for Evidently drift detector)
- data/processed/physionet_demo_cohort.csv (20 real hold-out test patients for realtime dashboard demo)

Usage:
    python -m data_pipeline.physionet_loader --data-dir data/physionet2019 --output-dir data/processed
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, List, Tuple

import numpy as np
import pandas as pd

from feature_engineering.physionet_features import (
    LAB_COLS,
    PHYSIONET_TO_CANONICAL,
    RAW_MODEL_COLS,
    VITAL_COLS,
)

REQUIRED_PSV_COLS = list(PHYSIONET_TO_CANONICAL.keys())


def _read_single_psv(args: Tuple[str, Path]) -> pd.DataFrame:
    hospital, path = args
    df = pd.read_csv(path, sep="|", usecols=REQUIRED_PSV_COLS)
    df = df.rename(columns=PHYSIONET_TO_CANONICAL)

    for col in RAW_MODEL_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype(np.float32)

    df["sepsis_label"] = df["sepsis_label"].fillna(0).astype(np.int8)
    df["hour"] = np.arange(len(df), dtype=np.int16)
    df["patient_id"] = path.stem
    df["hospital"] = hospital
    return df


def discover_psv_files(data_dir: Path, max_files: int | None = None) -> List[Tuple[str, Path]]:
    files: List[Tuple[str, Path]] = []
    for hosp in ("training_setA", "training_setB"):
        sub = data_dir / hosp
        if sub.is_dir():
            for p in sorted(sub.glob("*.psv")):
                files.append((hosp, p))

    if not files:
        for p in sorted(data_dir.rglob("*.psv")):
            hosp = p.parent.name if p.parent.name in {"training_setA", "training_setB"} else "all"
            files.append((hosp, p))

    if max_files is not None and max_files > 0:
        files = files[:max_files]
    return files


def load_physionet_dataset(
    data_dir: Path,
    max_files: int | None = None,
    workers: int = 8,
) -> pd.DataFrame:
    files = discover_psv_files(data_dir, max_files=max_files)
    if not files:
        raise FileNotFoundError(f"Không tìm thấy file .psv nào trong {data_dir}")

    print(f"Đang đọc {len(files):,} bệnh nhân PhysioNet 2019 từ {data_dir} ({workers} workers)...")
    if workers > 1 and len(files) >= 100:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            frames = list(ex.map(_read_single_psv, files, chunksize=128))
    else:
        frames = [_read_single_psv(item) for item in files]

    full_df = pd.concat(frames, ignore_index=True)
    full_df["patient_id"] = full_df["patient_id"].astype("category")
    full_df["hospital"] = full_df["hospital"].astype("category")
    return full_df


def split_physionet_by_patient(
    df: pd.DataFrame,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified split by (hospital, has_sepsis) strictly at patient level."""
    rng = np.random.default_rng(seed=random_seed)

    pat_meta = (
        df.groupby("patient_id", observed=True)
        .agg(
            hospital=("hospital", "first"),
            has_sepsis=("sepsis_label", "max"),
        )
        .reset_index()
    )

    train_ids: List[Any] = []
    val_ids: List[Any] = []
    test_ids: List[Any] = []

    for (_hosp, _sep), grp in pat_meta.groupby(["hospital", "has_sepsis"], observed=True):
        pids = rng.permutation(grp["patient_id"].to_numpy())
        n = len(pids)
        n_test = max(1, int(round(n * test_ratio)))
        n_val = max(1, int(round(n * val_ratio)))
        test_ids.extend(pids[:n_test])
        val_ids.extend(pids[n_test : n_test + n_val])
        train_ids.extend(pids[n_test + n_val :])

    train_set = set(train_ids)
    val_set = set(val_ids)
    test_set = set(test_ids)
    assert not (train_set & val_set) and not (train_set & test_set) and not (val_set & test_set)

    train_df = df[df["patient_id"].isin(train_set)].reset_index(drop=True)
    val_df = df[df["patient_id"].isin(val_set)].reset_index(drop=True)
    test_df = df[df["patient_id"].isin(test_set)].reset_index(drop=True)

    for name, part in (("Train", train_df), ("Val", val_df), ("Test", test_df)):
        n_p = part["patient_id"].nunique()
        sep_p = int(part.groupby("patient_id", observed=True)["sepsis_label"].max().sum())
        pos_r = float(part["sepsis_label"].mean()) * 100.0
        print(f"  {name:5s}: {len(part):9,} rows | {n_p:6,} patients | Sepsis patients: {sep_p:4,} | Row pos: {pos_r:.2f}%")

    return train_df, val_df, test_df


def build_demo_cohort(test_df: pd.DataFrame, n_sepsis: int = 10, n_non_sepsis: int = 10) -> pd.DataFrame:
    """Select 20 realistic hold-out test patients (10 sepsis + 10 non-sepsis) for live dashboard demo."""
    pat_stats = (
        test_df.groupby("patient_id", observed=True)
        .agg(
            n_hours=("hour", "count"),
            has_sepsis=("sepsis_label", "max"),
            first_sep=("sepsis_label", lambda s: int(np.argmax(s.to_numpy() == 1)) if s.max() == 1 else -1),
        )
        .reset_index()
    )

    # Pick sepsis patients with onset between hour 8 and 36 so demo shows clear deterioration
    sep_candidates = pat_stats[
        (pat_stats["has_sepsis"] == 1) & (pat_stats["first_sep"] >= 8) & (pat_stats["first_sep"] <= 36)
    ].sort_values("n_hours", ascending=True)
    if len(sep_candidates) < n_sepsis:
        sep_candidates = pat_stats[pat_stats["has_sepsis"] == 1]

    non_candidates = pat_stats[
        (pat_stats["has_sepsis"] == 0) & (pat_stats["n_hours"] >= 24) & (pat_stats["n_hours"] <= 48)
    ]
    if len(non_candidates) < n_non_sepsis:
        non_candidates = pat_stats[pat_stats["has_sepsis"] == 0]

    chosen_sep = sep_candidates["patient_id"].head(n_sepsis).tolist()
    chosen_non = non_candidates["patient_id"].head(n_non_sepsis).tolist()
    chosen_all = chosen_sep + chosen_non

    demo = test_df[test_df["patient_id"].isin(chosen_all)].copy()
    # Map hold-out PhysioNet patient IDs cleanly to P001..P020 while preserving source_patient_id
    id_map = {orig: f"P{idx + 1:03d}" for idx, orig in enumerate(chosen_all)}
    demo["source_patient_id"] = demo["patient_id"].astype(str)
    demo["patient_id"] = demo["source_patient_id"].map(id_map)
    demo = demo.sort_values(["hour", "patient_id"]).reset_index(drop=True)
    return demo


def export_physionet_splits(
    data_dir: Path,
    output_dir: Path,
    max_files: int | None = None,
    workers: int = 8,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    full_df = load_physionet_dataset(data_dir, max_files=max_files, workers=workers)

    print("\n=== Patient-stratified split (hospital + sepsis) ===")
    train_df, val_df, test_df = split_physionet_by_patient(full_df)

    train_path = output_dir / "physionet_train.parquet"
    val_path = output_dir / "physionet_val.parquet"
    test_path = output_dir / "physionet_test.parquet"

    train_df.to_parquet(train_path, index=False)
    val_df.to_parquet(val_path, index=False)
    test_df.to_parquet(test_path, index=False)
    print(f"\nSaved splits:\n  - {train_path}\n  - {val_path}\n  - {test_path}")

    # Export reference dataset for Evidently drift detection (10,000 rows from real training data)
    ref_cols = ["patient_id", "hour"] + VITAL_COLS + LAB_COLS
    ref_sample = train_df[ref_cols].sample(min(len(train_df), 10_000), random_state=42).copy()
    ref_sample["patient_id"] = ref_sample["patient_id"].astype(str)
    ref_path = output_dir / "features_train.parquet"
    ref_sample.to_parquet(ref_path, index=False)
    print(f"  - {ref_path} ({len(ref_sample):,} reference rows for Evidently drift)")

    # Export 20 real hold-out test patients for live realtime simulation on Dashboard
    demo_df = build_demo_cohort(test_df, n_sepsis=10, n_non_sepsis=10)
    demo_path = output_dir / "physionet_demo_cohort.csv"
    demo_df.to_csv(demo_path, index=False)
    print(f"  - {demo_path} ({demo_df['patient_id'].nunique()} real hold-out patients, {len(demo_df):,} hourly rows)")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare PhysioNet 2019 Parquet splits + demo cohort")
    parser.add_argument("--data-dir", type=Path, default=Path("data/physionet2019"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--max-files", type=int, default=None)
    parser.add_argument("--workers", type=int, default=8)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    export_physionet_splits(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        max_files=args.max_files,
        workers=args.workers,
    )
