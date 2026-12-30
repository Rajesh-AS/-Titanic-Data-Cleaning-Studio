"""Unit tests for the pure data-cleaning module (app.cleaning)."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.cleaning import (
    DataValidationError,
    clean_titanic_dataset,
    dataframe_to_csv_bytes,
    detect_missing_values,
    encode_categorical_columns,
    impute_missing_values,
    load_csv_bytes,
    load_csv_path,
    render_age_distribution_chart,
    summarize_dataset,
    validate_titanic_dataframe,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TITANIC_CSV = PROJECT_ROOT / "Titanic-Dataset.csv"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _sample_small_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "PassengerId": [1, 2, 3, 4, 5],
            "Survived": [0, 1, 1, 0, 1],
            "Sex": ["male", "female", "female", "male", np.nan],
            "Age": [20.0, 30.0, np.nan, 40.0, 100.0],
            "Fare": [10.0, np.nan, 20.0, 30.0, 40.0],
            "Embarked": ["S", "C", "S", np.nan, "Q"],
            "Cabin": [np.nan, "C85", np.nan, np.nan, "E46"],
        }
    )


class TestCsvLoadingAndValidation:
    def test_load_real_titanic_csv(self) -> None:
        df = load_csv_path(TITANIC_CSV)
        assert df.shape == (891, 12)
        validate_titanic_dataframe(df)

    def test_reject_empty_bytes(self) -> None:
        with pytest.raises(DataValidationError, match="empty"):
            load_csv_bytes(b"")

    def test_reject_whitespace_only(self) -> None:
        with pytest.raises(DataValidationError, match="whitespace"):
            load_csv_bytes(b"   \n\t\r\n")

    def test_reject_oversized_bytes(self) -> None:
        with pytest.raises(DataValidationError, match="exceeds"):
            load_csv_bytes(b"Age,Sex,Embarked\n22,male,S\n", max_bytes=10)

    def test_reject_binary_payload(self) -> None:
        with pytest.raises(DataValidationError, match="binary"):
            load_csv_bytes(b"PK\x03\x04\x00\x00binarycontent")

    def test_reject_missing_required_columns(self) -> None:
        df = pd.DataFrame({"PassengerId": [1, 2], "Name": ["A", "B"]})
        with pytest.raises(DataValidationError, match="Age, Sex, Embarked"):
            validate_titanic_dataframe(df)

    def test_reject_non_numeric_age(self) -> None:
        df = pd.DataFrame({"Age": ["twenty", "30"], "Sex": ["male", "female"], "Embarked": ["S", "C"]})
        with pytest.raises(DataValidationError, match="non-numeric"):
            validate_titanic_dataframe(df)

    def test_reject_all_null_age(self) -> None:
        df = pd.DataFrame({"Age": [np.nan, np.nan], "Sex": ["male", "female"], "Embarked": ["S", "C"]})
        with pytest.raises(DataValidationError, match="no non-null"):
            validate_titanic_dataframe(df)


class TestSummaryAndMissingDetection:
    def test_real_titanic_summary_and_missing_counts(self) -> None:
        df = load_csv_path(TITANIC_CSV)
        summary = summarize_dataset(df)
        assert summary.row_count == 891
        assert summary.col_count == 12
        assert "RangeIndex: 891 entries" in summary.info_text
        assert "Data columns" in summary.info_text
        assert len(summary.numeric_describe_rows) == 8  # count, mean, std, min, 25%, 50%, 75%, max

        missing_map = {item.column: item.missing_count for item in detect_missing_values(df)}
        assert missing_map["Age"] == 177
        assert missing_map["Cabin"] == 687
        assert missing_map["Embarked"] == 2
        assert missing_map["Fare"] == 0


class TestImputation:
    def test_median_imputation_does_not_mutate_input(self) -> None:
        df = _sample_small_df()
        original_age_nulls = int(df["Age"].isna().sum())

        cleaned, actions = impute_missing_values(df, strategy="median", cabin_strategy="drop")

        # Input must remain untouched
        assert int(df["Age"].isna().sum()) == original_age_nulls
        assert "Cabin" in df.columns

        # Median of [20, 30, 40, 100] = 35.0
        assert cleaned.loc[2, "Age"] == pytest.approx(35.0)
        # Median of [10, 20, 30, 40] = 25.0
        assert cleaned.loc[1, "Fare"] == pytest.approx(25.0)
        # Mode of Embarked = 'S'
        assert cleaned.loc[3, "Embarked"] == "S"
        # Mode of Sex (tie broken deterministically) is filled with non-null
        assert pd.notna(cleaned.loc[4, "Sex"])
        # Cabin dropped
        assert "Cabin" not in cleaned.columns
        assert cleaned.isna().sum().sum() == 0
        assert {a.column for a in actions} == {"Age", "Fare", "Sex", "Embarked", "Cabin"}

    def test_mean_imputation(self) -> None:
        df = _sample_small_df()
        cleaned, _ = impute_missing_values(df, strategy="mean", cabin_strategy="keep")

        # Mean of [20, 30, 40, 100] = 47.5
        assert cleaned.loc[2, "Age"] == pytest.approx(47.5)
        # Mean of [10, 20, 30, 40] = 25.0
        assert cleaned.loc[1, "Fare"] == pytest.approx(25.0)
        assert "Cabin" in cleaned.columns
        assert int(cleaned["Cabin"].isna().sum()) == 3

    def test_cabin_fill_unknown_adds_has_cabin_flag(self) -> None:
        df = _sample_small_df()
        cleaned, _ = impute_missing_values(df, strategy="median", cabin_strategy="fill_unknown")
        assert "HasCabin" in cleaned.columns
        assert cleaned["Cabin"].tolist() == ["Unknown", "C85", "Unknown", "Unknown", "E46"]
        assert cleaned["HasCabin"].tolist() == [0, 1, 0, 0, 1]

    def test_invalid_strategy_raises(self) -> None:
        df = _sample_small_df()
        with pytest.raises(DataValidationError, match="Invalid imputation strategy"):
            impute_missing_values(df, strategy="mode")
        with pytest.raises(DataValidationError, match="Invalid cabin strategy"):
            impute_missing_values(df, cabin_strategy="explode")


class TestEncoding:
    def test_label_and_one_hot_encoding_preserve_originals(self) -> None:
        df = _sample_small_df()
        imputed, _ = impute_missing_values(df, strategy="median", cabin_strategy="drop")
        encoded, summary = encode_categorical_columns(imputed, drop_originals=False)

        assert "Sex" in encoded.columns
        assert "Embarked" in encoded.columns
        assert "Sex_encoded" in encoded.columns
        assert summary.sex_mapping == {"female": 0, "male": 1}
        assert summary.embarked_columns == ["Embarked_C", "Embarked_Q", "Embarked_S"]

        # One-hot rows must each sum to exactly 1
        row_sums = encoded[summary.embarked_columns].sum(axis=1)
        assert (row_sums == 1).all()

    def test_encoding_drop_originals(self) -> None:
        df = _sample_small_df()
        imputed, _ = impute_missing_values(df, strategy="median", cabin_strategy="drop")
        encoded, _ = encode_categorical_columns(imputed, drop_originals=True)
        assert "Sex" not in encoded.columns
        assert "Embarked" not in encoded.columns
        assert "Sex_encoded" in encoded.columns
        assert "Embarked_S" in encoded.columns

    def test_encoding_rejects_null_values(self) -> None:
        df = _sample_small_df()
        with pytest.raises(DataValidationError, match="Impute missing values"):
            encode_categorical_columns(df)


class TestVisualizationAndCsvExport:
    def test_chart_returns_valid_png_with_and_without_survived(self) -> None:
        df = load_csv_path(TITANIC_CSV)
        imputed, _ = impute_missing_values(df, strategy="median")
        png_with_surv = render_age_distribution_chart(
            raw_age=df["Age"],
            cleaned_age=imputed["Age"],
            strategy="median",
            impute_value=float(df["Age"].median()),
            survived=df["Survived"],
        )
        assert png_with_surv.startswith(PNG_MAGIC)
        assert len(png_with_surv) > 10_000

        png_no_surv = render_age_distribution_chart(
            raw_age=df["Age"],
            cleaned_age=imputed["Age"],
            strategy="median",
            impute_value=float(df["Age"].median()),
            survived=None,
        )
        assert png_no_surv.startswith(PNG_MAGIC)
        assert len(png_no_surv) > 10_000

    def test_full_pipeline_and_csv_export_roundtrip(self) -> None:
        df = load_csv_path(TITANIC_CSV)
        result = clean_titanic_dataset(df, strategy="median", cabin_strategy="drop")

        assert result.raw_summary.total_missing == 177 + 687 + 2
        assert result.cleaned_summary.total_missing == 0
        assert result.age_fill_value == pytest.approx(28.0)
        assert result.chart_png_bytes.startswith(PNG_MAGIC)
        assert len(result.cleaned_preview_rows) == 12

        csv_bytes = dataframe_to_csv_bytes(result.cleaned_df)
        roundtrip = pd.read_csv(io.BytesIO(csv_bytes))
        assert len(roundtrip) == 891
        assert "Unnamed: 0" not in roundtrip.columns
        assert {"Sex_encoded", "Embarked_C", "Embarked_Q", "Embarked_S"}.issubset(roundtrip.columns)
        assert int(roundtrip.isna().sum().sum()) == 0
