"""Data loading, inspection, validation, preprocessing, and train-test splitting.

This module handles the official UCI Student Performance dataset
(student-mat.csv), checks data integrity, prevents data leakage by
encapsulating transformations inside Scikit-learn ColumnTransformer pipelines,
and exports a cleaned dataset to Dataset/processed_data.csv.
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "Dataset"
RAW_DATA_PATH = DATASET_DIR / "student-mat.csv"
PROCESSED_DATA_PATH = DATASET_DIR / "processed_data.csv"

UCI_DATASET_URL = "https://archive.ics.uci.edu/static/public/320/student+performance.zip"
RANDOM_SEED = 42
TEST_SIZE = 0.20

TARGET_COLUMN = "G3"

# Core numeric attributes directly mapped to the mathematical modelling equations.
# Note: UCI dataset does not contain "attendance percentage" or "assignment completion".
# "absences" serves as the empirical attendance proxy; assignment completion is excluded
# from the real-data models rather than fabricated.
CORE_BEHAVIORAL_FEATURES = ["studytime", "failures", "absences", "goout", "health"]
CORE_WITH_GRADES_FEATURES = ["studytime", "failures", "absences", "G1", "G2"]

NUMERIC_BEHAVIORAL_FEATURES = [
    "age",
    "Medu",
    "Fedu",
    "traveltime",
    "studytime",
    "failures",
    "famrel",
    "freetime",
    "goout",
    "Dalc",
    "Walc",
    "health",
    "absences",
]

CATEGORICAL_FEATURES = [
    "school",
    "sex",
    "address",
    "famsize",
    "Pstatus",
    "Mjob",
    "Fjob",
    "reason",
    "guardian",
    "schoolsup",
    "famsup",
    "paid",
    "activities",
    "nursery",
    "higher",
    "internet",
    "romantic",
]

EXPECTED_COLUMNS = NUMERIC_BEHAVIORAL_FEATURES + CATEGORICAL_FEATURES + ["G1", "G2", "G3"]

VALUE_BOUNDS: dict[str, tuple[int, int]] = {
    "age": (15, 22),
    "Medu": (0, 4),
    "Fedu": (0, 4),
    "traveltime": (1, 4),
    "studytime": (1, 4),
    "failures": (0, 4),
    "famrel": (1, 5),
    "freetime": (1, 5),
    "goout": (1, 5),
    "Dalc": (1, 5),
    "Walc": (1, 5),
    "health": (1, 5),
    "absences": (0, 93),
    "G1": (0, 20),
    "G2": (0, 20),
    "G3": (0, 20),
}

ALLOWED_CATEGORIES: dict[str, list[str]] = {
    "school": ["GP", "MS"],
    "sex": ["F", "M"],
    "address": ["U", "R"],
    "famsize": ["LE3", "GT3"],
    "Pstatus": ["T", "A"],
    "Mjob": ["teacher", "health", "services", "at_home", "other"],
    "Fjob": ["teacher", "health", "services", "at_home", "other"],
    "reason": ["home", "reputation", "course", "other"],
    "guardian": ["mother", "father", "other"],
    "schoolsup": ["yes", "no"],
    "famsup": ["yes", "no"],
    "paid": ["yes", "no"],
    "activities": ["yes", "no"],
    "nursery": ["yes", "no"],
    "higher": ["yes", "no"],
    "internet": ["yes", "no"],
    "romantic": ["yes", "no"],
}


def download_uci_dataset(target_dir: Path = DATASET_DIR, timeout: int = 30) -> Path:
    """Programmatically download and extract student-mat.csv from the UCI repository."""
    target_dir = Path(target_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    csv_path = target_dir / "student-mat.csv"

    try:
        response = requests.get(UCI_DATASET_URL, timeout=timeout)
        response.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(response.content)) as outer_zip:
            inner_bytes = outer_zip.read("student.zip")
        with zipfile.ZipFile(io.BytesIO(inner_bytes)) as inner_zip:
            inner_zip.extractall(target_dir)
    except Exception as exc:
        raise RuntimeError(
            "Unable to download the UCI Student Performance dataset automatically. "
            "Please download student-mat.csv from "
            "https://archive.ics.uci.edu/dataset/320/student+performance "
            f"and place it inside '{target_dir}'."
        ) from exc

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Archive extracted, but '{csv_path}' was not found."
        )
    return csv_path


def load_dataset(filepath: Path | str = RAW_DATA_PATH, auto_download: bool = False) -> pd.DataFrame:
    """Load the UCI student-mat.csv dataset with delimiter auto-detection."""
    path = Path(filepath)
    if not path.exists():
        if auto_download:
            path = download_uci_dataset(path.parent)
        else:
            raise FileNotFoundError(
                f"Dataset not found at '{path}'. Download student-mat.csv from "
                "https://archive.ics.uci.edu/dataset/320/student+performance "
                "and place it in the Dataset/ directory."
            )

    # UCI student-mat.csv uses ';' as separator, while processed CSVs use ','.
    with path.open("r", encoding="utf-8") as handle:
        header_line = handle.readline()
    sep = ";" if ";" in header_line else ","

    df = pd.read_csv(path, sep=sep)
    missing_cols = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing expected columns: {missing_cols}")

    return df


def load_uploaded_csv(file_bytes: bytes) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any], bool]:
    """Parse an uploaded CSV (UCI schema or custom tabular schema) cleanly.

    Returns (raw_df, cleaned_df, inspection_dict, is_uci_schema).
    """
    if not file_bytes:
        raise ValueError("Uploaded CSV file is empty.")

    text: str | None = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            text = file_bytes.decode(encoding)
            break
        except UnicodeDecodeError:
            continue
    if text is None:
        raise ValueError("Unable to decode CSV file. Please save it as UTF-8.")

    first_line = text.splitlines()[0] if text.splitlines() else ""
    if ";" in first_line and first_line.count(";") >= first_line.count(","):
        sep = ";"
    elif "\t" in first_line and first_line.count("\t") >= first_line.count(","):
        sep = "\t"
    else:
        sep = ","

    raw_df = pd.read_csv(io.StringIO(text), sep=sep)
    if raw_df.empty or raw_df.shape[1] < 2:
        raise ValueError("Uploaded CSV must contain at least 1 data row and 2 columns.")

    is_uci_schema = set(EXPECTED_COLUMNS).issubset(raw_df.columns)
    if is_uci_schema:
        cleaned_df = clean_dataset(raw_df)
    else:
        cleaned_df = raw_df.copy().drop_duplicates().reset_index(drop=True)
        for col in cleaned_df.select_dtypes(include=["object", "string"]).columns:
            cleaned_df[col] = cleaned_df[col].astype("string").str.strip().astype(object)

    inspection = inspect_dataset(raw_df)
    inspection["is_uci_schema"] = is_uci_schema
    return raw_df, cleaned_df, inspection, is_uci_schema


def inspect_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Inspect shape, head, missing values, duplicates, types, and range validity."""
    missing_by_col = df.isnull().sum().to_dict()
    total_missing = int(df.isnull().sum().sum())
    duplicate_count = int(df.duplicated().sum())

    invalid_counts: dict[str, int] = {}
    for col, (low, high) in VALUE_BOUNDS.items():
        if col in df.columns:
            numeric_series = pd.to_numeric(df[col], errors="coerce")
            invalid_mask = numeric_series.notna() & ((numeric_series < low) | (numeric_series > high))
            invalid_counts[col] = int(invalid_mask.sum())

    for col, allowed in ALLOWED_CATEGORIES.items():
        if col in df.columns:
            non_null = df[col].dropna().astype(str)
            invalid_counts[col] = int((~non_null.isin(allowed)).sum())

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "head": df.head(5),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "missing_by_column": {k: int(v) for k, v in missing_by_col.items()},
        "total_missing": total_missing,
        "duplicate_rows": duplicate_count,
        "invalid_value_counts": {k: v for k, v in invalid_counts.items() if v > 0},
    }


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Validate types, remove duplicates, enforce valid ranges, and drop missing targets."""
    cleaned = df.copy()

    # Enforce numeric dtypes for all numeric columns
    for col in VALUE_BOUNDS:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    # Strip whitespace on categorical columns
    for col in CATEGORICAL_FEATURES:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].astype("string").str.strip()

    # Drop rows with missing target G3 (cannot impute ground truth target safely)
    if TARGET_COLUMN in cleaned.columns:
        cleaned = cleaned.dropna(subset=[TARGET_COLUMN])

    # Remove duplicate rows if any
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    # Replace out-of-bounds numeric entries with NaN so the pipeline imputer handles them
    for col, (low, high) in VALUE_BOUNDS.items():
        if col in cleaned.columns:
            out_of_range = (cleaned[col] < low) | (cleaned[col] > high)
            if out_of_range.any():
                cleaned.loc[out_of_range, col] = np.nan

    # Replace unexpected categorical labels with np.nan for pipeline imputation
    for col, allowed in ALLOWED_CATEGORIES.items():
        if col in cleaned.columns:
            invalid_cat = cleaned[col].notna() & (~cleaned[col].isin(allowed))
            if invalid_cat.any():
                cleaned.loc[invalid_cat, col] = None

    # Convert string columns to object dtype with np.nan missing markers for sklearn compatibility
    for col in CATEGORICAL_FEATURES:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].astype(object).where(cleaned[col].notna(), np.nan)

    return cleaned


def get_feature_groups(
    include_previous_grades: bool = True,
    mode: str = "full",
) -> tuple[list[str], list[str]]:
    """Return (numeric_features, categorical_features) for Experiment A or B.

    Args:
        include_previous_grades: If True, includes G1 and G2 (Experiment B).
            If False, excludes G1 and G2 (Experiment A).
        mode: 'full' for all dataset features, or 'core' for the focused
            interpretable numerical feature set.
    """
    if mode == "core":
        num_cols = list(CORE_WITH_GRADES_FEATURES if include_previous_grades else CORE_BEHAVIORAL_FEATURES)
        return num_cols, []

    if mode == "full":
        num_cols = list(NUMERIC_BEHAVIORAL_FEATURES)
        if include_previous_grades:
            num_cols.extend(["G1", "G2"])
        return num_cols, list(CATEGORICAL_FEATURES)

    raise ValueError(f"Unsupported feature mode '{mode}'. Expected 'full' or 'core'.")


def build_preprocessor(
    numeric_features: list[str],
    categorical_features: list[str],
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """Create a Scikit-learn ColumnTransformer that prevents data leakage.

    All imputers, scalers, and encoders are fitted strictly on the training
    fold during Pipeline.fit() and applied consistently at evaluation and
    inference time.
    """
    num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    numeric_transformer = Pipeline(steps=num_steps)

    transformers: list[tuple[str, Any, list[str]]] = [
        ("num", numeric_transformer, numeric_features),
    ]

    if categorical_features:
        categorical_transformer = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                (
                    "encoder",
                    OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False),
                ),
            ]
        )
        transformers.append(("cat", categorical_transformer, categorical_features))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def split_data(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str = TARGET_COLUMN,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform an 80:20 train-test split with a fixed random seed."""
    if target_col in feature_cols:
        raise ValueError(f"Data leakage error: target '{target_col}' cannot be in features.")

    X = df[feature_cols].copy()
    y = df[target_col].astype(float).copy()
    return train_test_split(X, y, test_size=test_size, random_state=random_state)


def save_processed_dataset(
    df: pd.DataFrame,
    output_path: Path | str = PROCESSED_DATA_PATH,
) -> Path:
    """Clean and persist the processed dataset with deterministic column formatting."""
    cleaned = clean_dataset(df)
    # Add clean helper columns for dashboard readability without altering original attributes
    processed = cleaned.copy()
    processed["avg_previous_grade"] = ((processed["G1"] + processed["G2"]) / 2.0).round(2)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    processed.to_csv(out_path, index=False)
    return out_path


if __name__ == "__main__":
    raw_df = load_dataset(RAW_DATA_PATH, auto_download=True)
    report = inspect_dataset(raw_df)
    print(f"Loaded dataset: {report['rows']} rows x {report['columns']} columns")
    print(f"Missing values: {report['total_missing']} | Duplicates: {report['duplicate_rows']}")
    print("Invalid values:", report["invalid_value_counts"] or "None")
    saved_path = save_processed_dataset(raw_df, PROCESSED_DATA_PATH)
    print(f"Saved processed dataset to: {saved_path}")
