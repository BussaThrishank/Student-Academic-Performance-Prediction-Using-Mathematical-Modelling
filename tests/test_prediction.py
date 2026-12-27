"""Automated Pytest suite for data preprocessing, mathematical models, predictions, and dashboard."""

from __future__ import annotations

import math
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from Source_Code.data_preprocessing import (
    CORE_WITH_GRADES_FEATURES,
    PROCESSED_DATA_PATH,
    RAW_DATA_PATH,
    build_preprocessor,
    clean_dataset,
    inspect_dataset,
    load_dataset,
    load_uploaded_csv,
    split_data,
)
from Source_Code.evaluation import (
    calculate_mae,
    calculate_mse,
    calculate_r2,
    calculate_rmse,
)
from Source_Code.mathematical_model import (
    compute_correlation_analysis,
    fit_least_squares,
    fit_univariate_polynomial,
)
from Source_Code.prediction import (
    MODEL_REGISTRY,
    load_model_bundle,
    predict_batch_dataframe,
    predict_from_custom_dataset,
    predict_student_grade,
)
from Source_Code.train_model import train_all_models

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def test_dataset_loads_correctly() -> None:
    df = load_dataset(RAW_DATA_PATH, auto_download=False)
    assert df.shape == (395, 33)
    assert {"studytime", "failures", "absences", "G1", "G2", "G3"}.issubset(df.columns)


def test_dataset_inspection_and_missing_value_handling() -> None:
    df = load_dataset(RAW_DATA_PATH, auto_download=False)
    report = inspect_dataset(df)
    assert report["rows"] == 395
    assert report["columns"] == 33
    assert report["total_missing"] == 0

    # Introduce synthetic missingness and out-of-range values into a copy to test cleaning + pipeline imputation
    dirty = df.copy()
    dirty.loc[0, "studytime"] = np.nan
    dirty.loc[1, "absences"] = -5  # invalid negative absence -> replaced with NaN
    dirty.loc[2, "schoolsup"] = "invalid_category"  # invalid category -> replaced with NA

    cleaned = clean_dataset(dirty)
    assert len(cleaned) == 395
    assert pd.isna(cleaned.loc[1, "absences"])
    assert pd.isna(cleaned.loc[2, "schoolsup"])

    prep = build_preprocessor(["studytime", "absences"], ["schoolsup"], scale_numeric=True)
    transformed = prep.fit_transform(cleaned[["studytime", "absences", "schoolsup"]])
    assert not np.isnan(transformed).any()


def test_data_leakage_guard() -> None:
    df = clean_dataset(load_dataset(RAW_DATA_PATH, auto_download=False))
    with pytest.raises(ValueError, match="Data leakage"):
        split_data(df, feature_cols=["studytime", "G3"], target_col="G3")


def test_mathematical_least_squares_and_metrics() -> None:
    # Exact noiseless linear data: y = 2 + 3*x1 - 1.5*x2
    rng = np.random.default_rng(42)
    X = pd.DataFrame({"x1": rng.uniform(0, 10, 50), "x2": rng.uniform(0, 10, 50)})
    y = 2.0 + 3.0 * X["x1"] - 1.5 * X["x2"]
    ols = fit_least_squares(X, y)
    assert pytest.approx(ols.intercept, abs=1e-6) == 2.0
    assert pytest.approx(ols.coefficients["x1"], abs=1e-6) == 3.0
    assert pytest.approx(ols.coefficients["x2"], abs=1e-6) == -1.5
    assert ols.sse_train < 1e-10

    # Evaluation formulas check
    y_true = np.array([10.0, 12.0, 14.0])
    y_pred = np.array([11.0, 12.0, 13.0])
    assert pytest.approx(calculate_mae(y_true, y_pred), abs=1e-6) == 2.0 / 3.0
    assert pytest.approx(calculate_mse(y_true, y_pred), abs=1e-6) == 2.0 / 3.0
    assert pytest.approx(calculate_rmse(y_true, y_pred), abs=1e-6) == math.sqrt(2.0 / 3.0)
    assert pytest.approx(calculate_r2(y_true, y_pred), abs=1e-6) == 0.75

    # Correlation and univariate polynomial sanity check
    df = clean_dataset(load_dataset(RAW_DATA_PATH, auto_download=False))
    corr = compute_correlation_analysis(df)
    assert "matrix" in corr and "G3" in corr["matrix"].columns
    poly = fit_univariate_polynomial(df["G2"], df["G3"], degree=2, feature_name="G2")
    assert len(poly["coefficients"]) == 3


def test_models_train_and_files_load(tmp_path: Path) -> None:
    # Verify existing persisted models load properly
    for key, path in MODEL_REGISTRY.items():
        assert path.exists(), f"Missing trained model artifact: {path}"
        bundle = load_model_bundle(key)
        assert "pipeline" in bundle
        assert "metrics" in bundle

    # Verify training runs end-to-end cleanly in an isolated temp directory
    summary = train_all_models(raw_path=RAW_DATA_PATH, models_dir=tmp_path)
    assert summary["total_records"] == 395
    assert (tmp_path / "linear_model.pkl").exists()
    assert (tmp_path / "polynomial_model.pkl").exists()
    assert PROCESSED_DATA_PATH.exists()


@pytest.mark.parametrize(
    "sample_input",
    [
        {"studytime": 2, "failures": 0, "absences": 4, "G1": 12, "G2": 13},
        {"studytime": 1, "failures": 3, "absences": 30, "G1": 4, "G2": 0},
        {"studytime": 4, "failures": 0, "absences": 0, "G1": 19, "G2": 19},
    ],
)
def test_predictions_are_numeric_and_within_valid_range(sample_input: dict) -> None:
    for model_key in ["linear_exp_b_core", "polynomial_exp_b"]:
        res = predict_student_grade(sample_input, model_key_or_path=model_key)
        pred = res["predicted_grade"]
        assert isinstance(pred, float)
        assert not math.isnan(pred)
        assert 0.0 <= pred <= 20.0


def test_prediction_rejects_invalid_inputs() -> None:
    # Empty dictionary
    with pytest.raises(ValueError):
        predict_student_grade({}, model_key_or_path="linear_exp_b_core")

    # Missing required feature (G2)
    with pytest.raises(ValueError, match="Missing required input feature"):
        predict_student_grade(
            {"studytime": 2, "failures": 0, "absences": 4, "G1": 12},
            model_key_or_path="linear_exp_b_core",
        )

    # Out-of-bounds G1 (>20)
    with pytest.raises(ValueError, match="outside the valid UCI range"):
        predict_student_grade(
            {"studytime": 2, "failures": 0, "absences": 4, "G1": 25, "G2": 12},
            model_key_or_path="linear_exp_b_core",
        )

    # Negative absences
    with pytest.raises(ValueError, match="outside the valid UCI range"):
        predict_student_grade(
            {"studytime": 2, "failures": 0, "absences": -2, "G1": 12, "G2": 12},
            model_key_or_path="linear_exp_b_core",
        )

    # Non-numeric value
    with pytest.raises(ValueError, match="Invalid numeric value"):
        predict_student_grade(
            {"studytime": "lots", "failures": 0, "absences": 4, "G1": 12, "G2": 12},
            model_key_or_path="linear_exp_b_core",
        )

    # NaN value
    with pytest.raises(ValueError, match="cannot be NaN"):
        predict_student_grade(
            {"studytime": 2, "failures": 0, "absences": float("nan"), "G1": 12, "G2": 12},
            model_key_or_path="linear_exp_b_core",
        )


def test_uploaded_csv_and_batch_prediction() -> None:
    # 1. UCI-schema CSV upload (student-por.csv)
    por_path = PROJECT_ROOT / "Dataset" / "student-por.csv"
    raw_df, cleaned_df, inspection, is_uci = load_uploaded_csv(por_path.read_bytes())
    assert is_uci is True
    assert raw_df.shape[0] == 649
    assert len(cleaned_df) == 649
    assert inspection["columns"] == 33

    # 2. Custom non-UCI CSV upload
    custom_csv = b"hours,attendance,prev_score,final_score\n5,90,78,82\n2,65,55,58\n"
    raw_c, cleaned_c, _, is_uci_c = load_uploaded_csv(custom_csv)
    assert is_uci_c is False
    assert list(raw_c.columns) == ["hours", "attendance", "prev_score", "final_score"]
    assert len(cleaned_c) == 2

    # 3. Batch prediction with one valid row and one invalid row
    batch_df = pd.DataFrame(
        [
            {"studytime": 3, "failures": 0, "absences": 2, "G1": 14, "G2": 15},
            {"studytime": 3, "failures": 0, "absences": -1, "G1": 14, "G2": 15},
        ]
    )
    out = predict_batch_dataframe(batch_df, model_key_or_path="linear_exp_b_core")
    assert out.loc[0, "Status"] == "OK"
    assert 0.0 <= float(out.loc[0, "Predicted_G3"]) <= 20.0
    assert str(out.loc[1, "Status"]).startswith("Invalid row 2")

    # 4. Column mapping for custom CSV headers
    renamed_df = pd.DataFrame(
        [{"Student": "Aarav", "hrs": 3, "fails": 0, "miss": 2, "m1": 14, "m2": 15}]
    )
    mapped_out = predict_batch_dataframe(
        renamed_df,
        model_key_or_path="linear_exp_b_core",
        column_mapping={"studytime": "hrs", "failures": "fails", "absences": "miss", "G1": "m1", "G2": "m2"},
    )
    assert mapped_out.loc[0, "Student"] == "Aarav"
    assert mapped_out.loc[0, "Status"] == "OK"
    assert 0.0 <= float(mapped_out.loc[0, "Predicted_G3"]) <= 20.0

    # 5. Train on custom CSV and predict new students
    train_custom = pd.DataFrame(
        {
            "hours": [2, 4, 6, 8, 10, 12],
            "attendance": [60, 70, 75, 85, 90, 95],
            "score": [50, 60, 70, 80, 90, 96],
        }
    )
    new_custom = pd.DataFrame({"Student": ["Maya"], "hours": [7], "attendance": [80]})
    pred_custom, meta = predict_from_custom_dataset(train_custom, "score", ["hours", "attendance"], new_custom)
    assert pred_custom.loc[0, "Status"] == "OK"
    assert 60.0 <= float(pred_custom.loc[0, "Predicted_score"]) <= 90.0
    assert meta["train_r2"] > 0.95


def test_streamlit_dashboard_starts_successfully() -> None:
    """Verify the Streamlit app compiles and starts cleanly without runtime import errors."""
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(PROJECT_ROOT / "app.py"),
            "--server.headless",
            "true",
            "--server.port",
            "8599",
        ],
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        time.sleep(3.5)
        poll_code = proc.poll()
        assert poll_code is None, f"Streamlit exited early with code {poll_code}: {proc.stderr.read()}"
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
