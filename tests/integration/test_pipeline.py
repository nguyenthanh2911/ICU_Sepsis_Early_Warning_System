"""Integration tests for the full data → clinical scores → early warning → T+6h labeling pipeline."""

from __future__ import annotations

import pytest


# ---------------------------------------------------------------------------
# TestClinicalAndEarlyWarningPipeline
# ---------------------------------------------------------------------------

class TestClinicalAndEarlyWarningPipeline:
    """End-to-end test: generate synthetic data → clinical scores → EarlyWarningPredictor."""

    @pytest.fixture(scope="class")
    def sample_df(self):
        from data_pipeline.data_generator import ICUSepsisGenerator

        gen = ICUSepsisGenerator(n_patients=2, hours=1, interval_minutes=5)
        return gen.generate_dataframe()

    def test_clinical_scores_computed_for_all_rows(self, sample_df):
        from feature_engineering.clinical_scores import (
            calculate_news2,
            calculate_qsofa,
            calculate_sofa,
        )

        sofa = sample_df.apply(calculate_sofa, axis=1)
        news2 = sample_df.apply(calculate_news2, axis=1)
        qsofa = sample_df.apply(calculate_qsofa, axis=1)

        assert len(sofa) == len(sample_df)
        assert (sofa >= 0).all()
        assert (news2 >= 0).all()
        assert qsofa.between(0, 2).all()

    def test_early_warning_predictor_returns_valid_output(self, sample_df):
        from ml.early_warning import EarlyWarningPredictor

        ew = EarlyWarningPredictor()
        first_pid = sample_df["patient_id"].iloc[0]
        rows = sample_df[sample_df["patient_id"] == first_pid].head(6)

        result = None
        for _, row in rows.iterrows():
            result = ew.predict_early_warning(
                patient_id=first_pid,
                current_vitals=row.to_dict(),
                risk_score_t6h=0.45,
            )

        assert result is not None
        assert 0.0 <= result["early_warning_probability"] <= 1.0
        assert result["early_warning_level"] in {"LOW", "MEDIUM", "HIGH"}
        assert result["time_window_minutes"] == 360
        assert isinstance(result["contributing_factors"], list)


# ---------------------------------------------------------------------------
# TestGeneratorDataframe
# ---------------------------------------------------------------------------

class TestGeneratorDataframe:
    """Tests for ICUSepsisGenerator.generate_dataframe()."""

    def test_generates_expected_row_count(self):
        from data_pipeline.data_generator import ICUSepsisGenerator

        gen = ICUSepsisGenerator(n_patients=2, hours=1, interval_minutes=5)
        df = gen.generate_dataframe()
        # 2 patients × (60min / 5min) = 24 rows
        assert len(df) == 24

    def test_all_required_columns_present(self):
        from data_pipeline.data_generator import ICUSepsisGenerator

        gen = ICUSepsisGenerator(n_patients=1, hours=1, interval_minutes=5)
        df = gen.generate_dataframe()
        required = [
            "patient_id", "timestamp", "heart_rate", "systolic_bp",
            "diastolic_bp", "temperature", "spo2", "respiratory_rate",
            "lactate", "wbc", "creatinine", "bilirubin", "platelet",
            "sepsis_label",
        ]
        for col in required:
            assert col in df.columns, f"Missing column: {col}"

    def test_sepsis_label_binary(self):
        from data_pipeline.data_generator import ICUSepsisGenerator

        gen = ICUSepsisGenerator(n_patients=5, hours=1, interval_minutes=5)
        df = gen.generate_dataframe()
        assert set(df["sepsis_label"].unique()).issubset({0, 1})

    def test_vitals_in_physiological_range(self):
        from data_pipeline.data_generator import ICUSepsisGenerator

        gen = ICUSepsisGenerator(n_patients=3, hours=2, interval_minutes=5)
        df = gen.generate_dataframe()
        assert df["heart_rate"].between(20, 250).all(), "heart_rate out of range"
        assert df["spo2"].between(50, 100).all(), "spo2 out of range"
        assert df["temperature"].between(30, 45).all(), "temperature out of range"


# ---------------------------------------------------------------------------
# TestT6HLabelingIntegration
# ---------------------------------------------------------------------------

class TestT6HLabelingIntegration:
    """Integration test: data_generator → create_t6h_labels → split_by_patient."""

    @pytest.fixture(scope="class")
    def t6h_data(self):
        from data_pipeline.data_generator import ICUSepsisGenerator
        from data_pipeline.labeling import create_t6h_labels, split_by_patient

        gen = ICUSepsisGenerator(n_patients=10, hours=24, interval_minutes=5)
        df_raw = gen.generate_dataframe()
        df_labeled = create_t6h_labels(df_raw)
        train, val, test = split_by_patient(df_labeled)
        return df_labeled, train, val, test

    def test_label_col_exists(self, t6h_data):
        from data_pipeline.labeling import LABEL_COL_T6H
        df_labeled = t6h_data[0]
        assert LABEL_COL_T6H in df_labeled.columns

    def test_has_positive_labels(self, t6h_data):
        from data_pipeline.labeling import LABEL_COL_T6H
        df_labeled = t6h_data[0]
        assert df_labeled[LABEL_COL_T6H].sum() > 0

    def test_no_leakage_train_val(self, t6h_data):
        _, train, val, _ = t6h_data
        overlap = set(train["patient_id"]) & set(val["patient_id"])
        assert len(overlap) == 0

    def test_no_leakage_train_test(self, t6h_data):
        _, train, _, test = t6h_data
        overlap = set(train["patient_id"]) & set(test["patient_id"])
        assert len(overlap) == 0

    def test_all_rows_covered(self, t6h_data):
        df_labeled, train, val, test = t6h_data
        total = len(train) + len(val) + len(test)
        assert total == len(df_labeled)

    def test_label_binary_values(self, t6h_data):
        from data_pipeline.labeling import LABEL_COL_T6H
        df_labeled = t6h_data[0]
        unique = set(df_labeled[LABEL_COL_T6H].unique())
        assert unique.issubset({0, 1})
