"""Pure, framework-free Titanic dataset inspection, cleaning, encoding, and plotting module."""

from __future__ import annotations

import base64
import io
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

# Must be set before importing pyplot/backends in headless server environments.
matplotlib.use("Agg")

import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from sklearn.preprocessing import LabelEncoder, OneHotEncoder

REQUIRED_COLUMNS: tuple[str, ...] = ("Age", "Sex", "Embarked")
NUMERIC_IMPUTE_STRATEGIES: tuple[str, ...] = ("median", "mean")
CABIN_STRATEGIES: tuple[str, ...] = ("drop", "fill_unknown", "keep")


class DataValidationError(ValueError):
    """Raised when an uploaded or supplied dataset fails validation."""


@dataclass(frozen=True)
class MissingValueReport:
    """Missing-value statistics for a single column."""

    column: str
    dtype: str
    missing_count: int
    missing_pct: float
    non_null_count: int


@dataclass(frozen=True)
class ImputationAction:
    """Audit record describing a single missing-value handling step."""

    column: str
    strategy: str
    fill_value: str
    missing_filled_count: int
    note: str


@dataclass(frozen=True)
class EncodingSummary:
    """Audit record describing categorical encoding outputs."""

    sex_column: str
    sex_mapping: dict[str, int]
    embarked_categories: list[str]
    embarked_columns: list[str]
    drop_original_categoricals: bool


@dataclass(frozen=True)
class DatasetSummary:
    """Comprehensive summary mirroring Pandas .info() and .describe()."""

    row_count: int
    col_count: int
    columns: list[str]
    info_text: str
    numeric_describe_columns: list[str]
    numeric_describe_rows: list[dict[str, str]]
    categorical_describe_columns: list[str]
    categorical_describe_rows: list[dict[str, str]]
    missing_reports: list[MissingValueReport]
    total_missing: int
    duplicate_rows: int


@dataclass(frozen=True)
class CleaningResult:
    """Full output of the end-to-end Titanic cleaning workflow."""

    raw_summary: DatasetSummary
    cleaned_summary: DatasetSummary
    cleaned_df: pd.DataFrame
    imputation_actions: list[ImputationAction]
    encoding_summary: EncodingSummary
    raw_preview_columns: list[str]
    raw_preview_rows: list[dict[str, Any]]
    cleaned_preview_columns: list[str]
    cleaned_preview_rows: list[dict[str, Any]]
    chart_png_bytes: bytes
    chart_base64: str
    strategy: str
    cabin_strategy: str
    drop_original_categoricals: bool
    age_fill_value: float
    age_mean_raw: float
    age_median_raw: float
    age_missing_count: int


def _format_scalar(value: Any) -> str:
    """Format numeric or object values cleanly for HTML/JSON display."""
    if pd.isna(value):
        return "—"
    if isinstance(value, (bool, np.bool_)):
        return str(bool(value))
    if isinstance(value, (int, np.integer)):
        return f"{int(value):,}"
    if isinstance(value, (float, np.floating)):
        if math.isnan(float(value)) or math.isinf(float(value)):
            return "—"
        if float(value).is_integer():
            return f"{int(value):,}"
        return f"{float(value):.3f}"
    return str(value)


def _df_preview_records(df: pd.DataFrame, max_rows: int = 12) -> tuple[list[str], list[dict[str, str]]]:
    """Convert the top rows of a DataFrame into display-friendly string dictionaries."""
    columns = list(df.columns)
    head = df.head(max_rows)
    rows: list[dict[str, str]] = []
    for _, row in head.iterrows():
        rows.append({col: _format_scalar(row[col]) for col in columns})
    return columns, rows


def load_csv_bytes(data: bytes, max_bytes: int | None = None) -> pd.DataFrame:
    """Parse raw CSV bytes into a Pandas DataFrame with strict validation."""
    if not data:
        raise DataValidationError("The uploaded CSV file is empty.")

    if max_bytes is not None and len(data) > max_bytes:
        limit_mb = max_bytes / (1024 * 1024)
        raise DataValidationError(
            f"Uploaded file exceeds the maximum allowed size of {limit_mb:.1f} MB."
        )

    # Reject obvious binary payloads masquerading as .csv files.
    if b"\x00" in data[:4096]:
        raise DataValidationError(
            "The uploaded file appears to be binary data, not a valid text CSV."
        )

    text: str | None = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            text = data.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    if text is None:
        raise DataValidationError("Unable to decode CSV file. Please use UTF-8 or Latin-1 encoding.")

    if not text.strip():
        raise DataValidationError("The uploaded CSV file contains only whitespace.")

    try:
        df = pd.read_csv(io.StringIO(text))
    except pd.errors.EmptyDataError as exc:
        raise DataValidationError("The CSV file contains no readable columns or rows.") from exc
    except pd.errors.ParserError as exc:
        raise DataValidationError(f"Malformed CSV structure: {exc}") from exc
    except Exception as exc:
        raise DataValidationError(f"Failed to parse CSV file: {exc}") from exc

    if df.empty or len(df.columns) == 0:
        raise DataValidationError("The CSV file must contain at least one column and one row.")

    # Normalize column headers by stripping accidental surrounding whitespace.
    df.columns = [str(col).strip() for col in df.columns]
    return df


def load_csv_path(path: Path, max_bytes: int | None = None) -> pd.DataFrame:
    """Load and validate a CSV file from disk."""
    if not path.exists() or not path.is_file():
        raise DataValidationError(f"Dataset file not found: {path.name}")
    return load_csv_bytes(path.read_bytes(), max_bytes=max_bytes)


def _coerce_numeric_column(df: pd.DataFrame, column: str) -> pd.Series:
    """Convert a column to numeric, raising a clear error on non-numeric strings."""
    series = df[column]
    if pd.api.types.is_numeric_dtype(series):
        return series.astype(float)

    converted = pd.to_numeric(series, errors="coerce")
    bad_mask = series.notna() & converted.isna()
    if bad_mask.any():
        examples = [str(v) for v in series[bad_mask].unique()[:3]]
        raise DataValidationError(
            f"Column '{column}' contains non-numeric values (e.g., {', '.join(examples)}). "
            "Numeric imputation requires numeric data."
        )
    return converted.astype(float)


def validate_titanic_dataframe(df: pd.DataFrame) -> None:
    """Validate that a DataFrame satisfies the Titanic cleaning contract."""
    if df is None or df.empty:
        raise DataValidationError("Dataset contains no rows.")

    missing_required = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_required:
        available = ", ".join(list(df.columns)[:12])
        raise DataValidationError(
            f"Missing required column(s): {', '.join(missing_required)}. "
            f"Expected at least: {', '.join(REQUIRED_COLUMNS)}. "
            f"Found columns: {available}"
        )

    age_numeric = _coerce_numeric_column(df, "Age")
    if age_numeric.notna().sum() == 0:
        raise DataValidationError("Column 'Age' has no non-null values available for imputation.")

    if "Fare" in df.columns:
        fare_numeric = _coerce_numeric_column(df, "Fare")
        if fare_numeric.isna().any() and fare_numeric.notna().sum() == 0:
            raise DataValidationError("Column 'Fare' has no non-null values available for imputation.")

    if df["Sex"].dropna().astype(str).str.strip().replace("", np.nan).dropna().empty:
        raise DataValidationError("Column 'Sex' contains no non-empty values to encode.")

    if df["Embarked"].dropna().astype(str).str.strip().replace("", np.nan).dropna().empty:
        raise DataValidationError("Column 'Embarked' contains no non-empty values to impute/encode.")


def capture_info_text(df: pd.DataFrame) -> str:
    """Capture the exact text produced by pandas DataFrame.info()."""
    buf = io.StringIO()
    df.info(buf=buf, show_counts=True)
    return buf.getvalue()


def detect_missing_values(df: pd.DataFrame) -> list[MissingValueReport]:
    """Return missing-value counts and percentages for every column."""
    total_rows = max(len(df), 1)
    reports: list[MissingValueReport] = []
    for col in df.columns:
        missing_count = int(df[col].isna().sum())
        non_null_count = int(len(df) - missing_count)
        missing_pct = round((missing_count / total_rows) * 100.0, 2)
        reports.append(
            MissingValueReport(
                column=str(col),
                dtype=str(df[col].dtype),
                missing_count=missing_count,
                missing_pct=missing_pct,
                non_null_count=non_null_count,
            )
        )
    reports.sort(key=lambda r: (-r.missing_count, r.column))
    return reports


def _describe_to_records(desc_df: pd.DataFrame) -> tuple[list[str], list[dict[str, str]]]:
    """Convert a DataFrame.describe() table into template-ready records."""
    if desc_df.empty:
        return [], []
    cols = ["statistic"] + [str(c) for c in desc_df.columns]
    rows: list[dict[str, str]] = []
    for stat_name, series in desc_df.iterrows():
        record = {"statistic": str(stat_name)}
        for col in desc_df.columns:
            record[str(col)] = _format_scalar(series[col])
        rows.append(record)
    return cols, rows


def summarize_dataset(df: pd.DataFrame) -> DatasetSummary:
    """Generate .info(), .describe(), and missing-value summaries for a DataFrame."""
    info_text = capture_info_text(df)
    numeric_df = df.select_dtypes(include=[np.number])
    object_df = df.select_dtypes(exclude=[np.number])

    num_cols, num_rows = (
        _describe_to_records(numeric_df.describe()) if not numeric_df.empty else ([], [])
    )
    cat_cols, cat_rows = (
        _describe_to_records(object_df.describe(include="all")) if not object_df.empty else ([], [])
    )
    missing_reports = detect_missing_values(df)
    total_missing = int(sum(r.missing_count for r in missing_reports))
    duplicate_rows = int(df.duplicated().sum())

    return DatasetSummary(
        row_count=int(len(df)),
        col_count=int(len(df.columns)),
        columns=[str(c) for c in df.columns],
        info_text=info_text,
        numeric_describe_columns=num_cols,
        numeric_describe_rows=num_rows,
        categorical_describe_columns=cat_cols,
        categorical_describe_rows=cat_rows,
        missing_reports=missing_reports,
        total_missing=total_missing,
        duplicate_rows=duplicate_rows,
    )


def _normalize_text_column(series: pd.Series) -> pd.Series:
    """Strip whitespace and convert blank strings to NaN while preserving nulls."""
    cleaned = series.copy()
    mask = cleaned.notna()
    cleaned.loc[mask] = cleaned.loc[mask].astype(str).str.strip()
    cleaned = cleaned.replace("", np.nan)
    return cleaned


def impute_missing_values(
    df: pd.DataFrame,
    strategy: str = "median",
    cabin_strategy: str = "drop",
) -> tuple[pd.DataFrame, list[ImputationAction]]:
    """Impute missing values in Age (and Fare if present), Embarked, Sex, and Cabin.

    Args:
        df: Validated Titanic DataFrame. Input is never mutated.
        strategy: Numeric imputation strategy for Age and Fare ('median' or 'mean').
        cabin_strategy: Handling for Cabin column ('drop', 'fill_unknown', or 'keep').

    Returns:
        Tuple of (imputed_dataframe, list_of_imputation_actions).
    """
    if strategy not in NUMERIC_IMPUTE_STRATEGIES:
        raise DataValidationError(
            f"Invalid imputation strategy {strategy!r}. Choose one of {NUMERIC_IMPUTE_STRATEGIES}."
        )
    if cabin_strategy not in CABIN_STRATEGIES:
        raise DataValidationError(
            f"Invalid cabin strategy {cabin_strategy!r}. Choose one of {CABIN_STRATEGIES}."
        )

    validate_titanic_dataframe(df)
    cleaned = df.copy()
    actions: list[ImputationAction] = []

    # 1. Age (numeric: median or mean)
    cleaned["Age"] = _coerce_numeric_column(cleaned, "Age")
    age_missing = int(cleaned["Age"].isna().sum())
    age_fill = float(cleaned["Age"].median() if strategy == "median" else cleaned["Age"].mean())
    if age_missing > 0:
        cleaned["Age"] = cleaned["Age"].fillna(age_fill)
    actions.append(
        ImputationAction(
            column="Age",
            strategy=strategy,
            fill_value=f"{age_fill:.4f}",
            missing_filled_count=age_missing,
            note=(
                f"Filled {age_missing} missing value(s) with {strategy} ({age_fill:.4f})."
                if age_missing > 0
                else f"No missing values detected ({strategy} = {age_fill:.4f})."
            ),
        )
    )

    # 2. Fare (optional numeric: median or mean)
    if "Fare" in cleaned.columns:
        cleaned["Fare"] = _coerce_numeric_column(cleaned, "Fare")
        fare_missing = int(cleaned["Fare"].isna().sum())
        fare_fill = float(
            cleaned["Fare"].median() if strategy == "median" else cleaned["Fare"].mean()
        )
        if fare_missing > 0:
            cleaned["Fare"] = cleaned["Fare"].fillna(fare_fill)
        actions.append(
            ImputationAction(
                column="Fare",
                strategy=strategy,
                fill_value=f"{fare_fill:.4f}",
                missing_filled_count=fare_missing,
                note=(
                    f"Filled {fare_missing} missing value(s) with {strategy} ({fare_fill:.4f})."
                    if fare_missing > 0
                    else f"No missing values detected ({strategy} = {fare_fill:.4f})."
                ),
            )
        )

    # 3. Sex (categorical: mode fallback if any missing values exist)
    cleaned["Sex"] = _normalize_text_column(cleaned["Sex"]).str.lower()
    sex_missing = int(cleaned["Sex"].isna().sum())
    sex_mode = str(cleaned["Sex"].mode(dropna=True).iloc[0])
    if sex_missing > 0:
        cleaned["Sex"] = cleaned["Sex"].fillna(sex_mode)
    actions.append(
        ImputationAction(
            column="Sex",
            strategy="mode",
            fill_value=sex_mode,
            missing_filled_count=sex_missing,
            note=(
                f"Filled {sex_missing} missing value(s) with mode ('{sex_mode}')."
                if sex_missing > 0
                else f"No missing values detected (mode = '{sex_mode}')."
            ),
        )
    )

    # 4. Embarked (categorical: mode imputation)
    cleaned["Embarked"] = _normalize_text_column(cleaned["Embarked"])
    embarked_missing = int(cleaned["Embarked"].isna().sum())
    embarked_mode = str(cleaned["Embarked"].mode(dropna=True).iloc[0])
    if embarked_missing > 0:
        cleaned["Embarked"] = cleaned["Embarked"].fillna(embarked_mode)
    actions.append(
        ImputationAction(
            column="Embarked",
            strategy="mode",
            fill_value=embarked_mode,
            missing_filled_count=embarked_missing,
            note=(
                f"Filled {embarked_missing} missing value(s) with mode ('{embarked_mode}')."
                if embarked_missing > 0
                else f"No missing values detected (mode = '{embarked_mode}')."
            ),
        )
    )

    # 5. Cabin (optional column with high sparsity in Kaggle Titanic)
    if "Cabin" in cleaned.columns:
        cabin_missing = int(cleaned["Cabin"].isna().sum())
        if cabin_strategy == "drop":
            cleaned = cleaned.drop(columns=["Cabin"])
            actions.append(
                ImputationAction(
                    column="Cabin",
                    strategy="drop",
                    fill_value="column dropped",
                    missing_filled_count=cabin_missing,
                    note=(
                        f"Dropped sparse Cabin column ({cabin_missing} missing, "
                        f"{(cabin_missing / max(len(df), 1)) * 100:.1f}%)."
                    ),
                )
            )
        elif cabin_strategy == "fill_unknown":
            cleaned["HasCabin"] = cleaned["Cabin"].notna().astype(int)
            cleaned["Cabin"] = _normalize_text_column(cleaned["Cabin"]).fillna("Unknown")
            actions.append(
                ImputationAction(
                    column="Cabin",
                    strategy="fill_unknown",
                    fill_value="Unknown",
                    missing_filled_count=cabin_missing,
                    note=(
                        f"Filled {cabin_missing} missing value(s) with 'Unknown' "
                        "and added binary indicator column 'HasCabin'."
                    ),
                )
            )
        else:
            actions.append(
                ImputationAction(
                    column="Cabin",
                    strategy="keep",
                    fill_value="unchanged",
                    missing_filled_count=0,
                    note=f"Retained original Cabin column ({cabin_missing} missing value(s)).",
                )
            )

    return cleaned, actions


def encode_categorical_columns(
    df: pd.DataFrame,
    drop_originals: bool = False,
) -> tuple[pd.DataFrame, EncodingSummary]:
    """Encode Sex with LabelEncoder and Embarked with OneHotEncoder.

    Args:
        df: Imputed DataFrame with non-null 'Sex' and 'Embarked' columns.
        drop_originals: If True, remove raw 'Sex' and 'Embarked' columns after encoding.

    Returns:
        Tuple of (encoded_dataframe, EncodingSummary).
    """
    if "Sex" not in df.columns or "Embarked" not in df.columns:
        raise DataValidationError("Both 'Sex' and 'Embarked' columns are required for encoding.")
    if df["Sex"].isna().any() or df["Embarked"].isna().any():
        raise DataValidationError(
            "Impute missing values in 'Sex' and 'Embarked' before categorical encoding."
        )

    encoded = df.copy()

    # LabelEncoder for binary/ordinal categorical column 'Sex'
    label_encoder = LabelEncoder()
    sex_values = encoded["Sex"].astype(str)
    encoded["Sex_encoded"] = label_encoder.fit_transform(sex_values).astype(int)
    sex_mapping = {str(label): int(idx) for idx, label in enumerate(label_encoder.classes_)}

    # OneHotEncoder for nominal categorical column 'Embarked'
    one_hot_encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore", dtype=int)
    embarked_matrix = one_hot_encoder.fit_transform(encoded[["Embarked"]].astype(str))
    embarked_categories = [str(cat) for cat in one_hot_encoder.categories_[0]]
    embarked_columns = [f"Embarked_{cat}" for cat in embarked_categories]

    ohe_df = pd.DataFrame(embarked_matrix, columns=embarked_columns, index=encoded.index)
    for col in embarked_columns:
        encoded[col] = ohe_df[col].astype(int)

    if drop_originals:
        encoded = encoded.drop(columns=["Sex", "Embarked"])

    summary = EncodingSummary(
        sex_column="Sex_encoded",
        sex_mapping=sex_mapping,
        embarked_categories=embarked_categories,
        embarked_columns=embarked_columns,
        drop_original_categoricals=drop_originals,
    )
    return encoded, summary


def render_age_distribution_chart(
    raw_age: pd.Series,
    cleaned_age: pd.Series,
    strategy: str,
    impute_value: float,
    survived: pd.Series | None = None,
) -> bytes:
    """Render a thread-safe 2-panel Matplotlib/Seaborn PNG chart of Age distribution."""
    raw_valid = pd.to_numeric(raw_age, errors="coerce").dropna()
    clean_valid = pd.to_numeric(cleaned_age, errors="coerce").dropna()

    sns.set_theme(style="whitegrid", context="notebook")
    fig = Figure(figsize=(12, 4.8), dpi=140, facecolor="#ffffff")
    canvas = FigureCanvasAgg(fig)
    axes = fig.subplots(1, 2)

    # Panel 1: Before vs. After imputation histogram + KDE
    ax1 = axes[0]
    sns.histplot(
        raw_valid,
        bins=28,
        stat="density",
        color="#3b82f6",
        alpha=0.35,
        edgecolor="#2563eb",
        linewidth=0.6,
        label=f"Before Imputation (n={len(raw_valid)})",
        ax=ax1,
    )
    if raw_valid.nunique() > 1:
        sns.kdeplot(raw_valid, color="#1d4ed8", linewidth=2.0, ax=ax1)

    sns.histplot(
        clean_valid,
        bins=28,
        stat="density",
        color="#14b8a6",
        alpha=0.28,
        edgecolor="#0d9488",
        linewidth=0.6,
        label=f"After {strategy.title()} Imputation (n={len(clean_valid)})",
        ax=ax1,
    )
    if clean_valid.nunique() > 1:
        sns.kdeplot(clean_valid, color="#0f766e", linewidth=2.0, linestyle="--", ax=ax1)

    ax1.axvline(
        impute_value,
        color="#d97706",
        linestyle=":",
        linewidth=2.2,
        label=f"{strategy.title()} = {impute_value:.2f} yrs",
    )
    ax1.set_title("Age Distribution: Raw vs. Imputed", fontsize=12, fontweight="bold", pad=10)
    ax1.set_xlabel("Age (years)")
    ax1.set_ylabel("Density")
    ax1.legend(frameon=True, facecolor="#ffffff", edgecolor="#e2e8f0", fontsize=8.5)
    sns.despine(ax=ax1)

    # Panel 2: Survival breakdown if Survived column exists, else boxplot comparison
    ax2 = axes[1]
    use_survival = False
    if survived is not None:
        surv_numeric = pd.to_numeric(survived, errors="coerce")
        valid_mask = surv_numeric.isin([0, 1]) & cleaned_age.notna()
        if valid_mask.sum() >= 2 and surv_numeric[valid_mask].nunique() == 2:
            use_survival = True
            plot_df = pd.DataFrame(
                {
                    "Age": pd.to_numeric(cleaned_age[valid_mask], errors="coerce"),
                    "Outcome": surv_numeric[valid_mask].map({0: "Did Not Survive", 1: "Survived"}),
                }
            )
            sns.histplot(
                data=plot_df,
                x="Age",
                hue="Outcome",
                bins=26,
                multiple="layer",
                stat="count",
                alpha=0.45,
                palette={"Did Not Survive": "#ef4444", "Survived": "#10b981"},
                kde=True,
                ax=ax2,
            )
            ax2.set_title("Imputed Age Distribution by Survival", fontsize=12, fontweight="bold", pad=10)
            ax2.set_xlabel("Age (years)")
            ax2.set_ylabel("Passenger Count")
            sns.despine(ax=ax2)

    if not use_survival:
        box_df = pd.DataFrame(
            {
                "Age": pd.concat([raw_valid, clean_valid], ignore_index=True),
                "Stage": (["Raw"] * len(raw_valid)) + ([f"Imputed ({strategy})"] * len(clean_valid)),
            }
        )
        sns.boxplot(
            data=box_df,
            y="Stage",
            x="Age",
            hue="Stage",
            legend=False,
            palette=["#93c5fd", "#5eead4"],
            ax=ax2,
        )
        ax2.set_title("Age Spread: Raw vs. Imputed", fontsize=12, fontweight="bold", pad=10)
        ax2.set_xlabel("Age (years)")
        ax2.set_ylabel("")
        sns.despine(ax=ax2)

    fig.tight_layout(pad=2.0)
    buffer = io.BytesIO()
    canvas.print_png(buffer)
    return buffer.getvalue()


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Serialize a cleaned DataFrame to UTF-8 CSV bytes without the index column."""
    return df.to_csv(index=False).encode("utf-8")


def clean_titanic_dataset(
    df: pd.DataFrame,
    strategy: str = "median",
    cabin_strategy: str = "drop",
    drop_original_categoricals: bool = False,
    preview_rows: int = 12,
) -> CleaningResult:
    """Run the complete Titanic inspection, imputation, encoding, and plotting pipeline."""
    validate_titanic_dataframe(df)

    raw_summary = summarize_dataset(df)
    raw_age_numeric = _coerce_numeric_column(df, "Age")
    age_mean_raw = float(raw_age_numeric.mean())
    age_median_raw = float(raw_age_numeric.median())
    age_missing_count = int(raw_age_numeric.isna().sum())
    age_fill_value = age_median_raw if strategy == "median" else age_mean_raw

    imputed_df, imputation_actions = impute_missing_values(
        df,
        strategy=strategy,
        cabin_strategy=cabin_strategy,
    )
    cleaned_df, encoding_summary = encode_categorical_columns(
        imputed_df,
        drop_originals=drop_original_categoricals,
    )
    cleaned_summary = summarize_dataset(cleaned_df)

    survived_series = df["Survived"] if "Survived" in df.columns else None
    chart_png = render_age_distribution_chart(
        raw_age=raw_age_numeric,
        cleaned_age=cleaned_df["Age"],
        strategy=strategy,
        impute_value=age_fill_value,
        survived=survived_series,
    )
    chart_b64 = base64.b64encode(chart_png).decode("ascii")

    raw_preview_cols, raw_preview_records = _df_preview_records(df, max_rows=preview_rows)
    clean_preview_cols, clean_preview_records = _df_preview_records(
        cleaned_df, max_rows=preview_rows
    )

    return CleaningResult(
        raw_summary=raw_summary,
        cleaned_summary=cleaned_summary,
        cleaned_df=cleaned_df,
        imputation_actions=imputation_actions,
        encoding_summary=encoding_summary,
        raw_preview_columns=raw_preview_cols,
        raw_preview_rows=raw_preview_records,
        cleaned_preview_columns=clean_preview_cols,
        cleaned_preview_rows=clean_preview_records,
        chart_png_bytes=chart_png,
        chart_base64=chart_b64,
        strategy=strategy,
        cabin_strategy=cabin_strategy,
        drop_original_categoricals=drop_original_categoricals,
        age_fill_value=age_fill_value,
        age_mean_raw=age_mean_raw,
        age_median_raw=age_median_raw,
        age_missing_count=age_missing_count,
    )
