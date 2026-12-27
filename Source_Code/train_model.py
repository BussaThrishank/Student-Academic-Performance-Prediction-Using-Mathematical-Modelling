"""Model training pipeline for Experiment A (no G1/G2) and Experiment B (with G1/G2).

Trains Simple Linear Regression, Multiple Linear Regression, and Polynomial Regression
(Degree 2) on an identical 80:20 train-test split (random_state=42) without data leakage,
computes exact evaluation metrics, persists trained model bundles to Models/, and
saves a structured summary JSON for reporting and the Streamlit dashboard.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures

from Source_Code.data_preprocessing import (
    CATEGORICAL_FEATURES,
    CORE_BEHAVIORAL_FEATURES,
    CORE_WITH_GRADES_FEATURES,
    PROCESSED_DATA_PATH,
    RANDOM_SEED,
    RAW_DATA_PATH,
    TARGET_COLUMN,
    TEST_SIZE,
    build_preprocessor,
    clean_dataset,
    get_feature_groups,
    load_dataset,
    save_processed_dataset,
    split_data,
)
from Source_Code.evaluation import build_comparison_table, evaluate_regression
from Source_Code.mathematical_model import fit_least_squares, fit_univariate_polynomial

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "Models"


def _compute_defaults(df_train: pd.DataFrame) -> dict[str, Any]:
    """Compute training-set medians and modes for optional form defaults."""
    defaults: dict[str, Any] = {}
    for col in df_train.columns:
        if pd.api.types.is_numeric_dtype(df_train[col]):
            defaults[col] = float(df_train[col].median())
        else:
            mode_vals = df_train[col].mode()
            defaults[col] = str(mode_vals.iloc[0]) if not mode_vals.empty else ""
    return defaults


def _residual_std_error(y_true: np.ndarray, y_pred: np.ndarray, n_params: int) -> float:
    """Compute Residual Standard Error s_e = sqrt(SSE / (n - p - 1)) on training fold."""
    sse = float(np.sum((np.asarray(y_true) - np.asarray(y_pred)) ** 2))
    dof = max(len(y_true) - n_params - 1, 1)
    return float(np.sqrt(sse / dof))


def _fit_and_score_pipeline(
    name: str,
    experiment: str,
    pipeline: Pipeline,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    numeric_features: list[str],
    categorical_features: list[str],
    defaults: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any], np.ndarray]:
    """Fit a Scikit-learn Pipeline, score on test data, and build a model bundle."""
    pipeline.fit(X_train, y_train)
    y_train_pred = pipeline.predict(X_train)
    y_test_pred = pipeline.predict(X_test)

    # Estimate effective parameter count from transformed design matrix
    transformed_train = pipeline[:-1].transform(X_train) if len(pipeline.steps) > 1 else X_train
    n_params = int(transformed_train.shape[1])
    rse = _residual_std_error(y_train.to_numpy(), y_train_pred, n_params)

    train_metrics = evaluate_regression(y_train, y_train_pred)
    test_metrics = evaluate_regression(y_test, y_test_pred)

    record = {
        "Experiment": experiment,
        "Model": name,
        "Features_Count": len(numeric_features) + len(categorical_features),
        "Train_R2": train_metrics["R2"],
        **test_metrics,
    }

    import sklearn

    bundle = {
        "model_name": name,
        "experiment": experiment,
        "sklearn_version": sklearn.__version__,
        "pipeline": pipeline,
        "feature_columns": numeric_features + categorical_features,
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "residual_std_error": round(rse, 4),
        "train_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
        "train_metrics": train_metrics,
        "metrics": test_metrics,
        "default_values": defaults,
    }
    return record, bundle, y_test_pred


def train_all_models(
    raw_path: Path = RAW_DATA_PATH,
    models_dir: Path = MODELS_DIR,
) -> dict[str, Any]:
    """Run full preprocessing, train Experiment A and B models, and persist artifacts."""
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    raw_df = load_dataset(raw_path, auto_download=True)
    cleaned_df = clean_dataset(raw_df)
    save_processed_dataset(raw_df, PROCESSED_DATA_PATH)

    # Use a single deterministic 80:20 index split across all models and experiments
    all_feature_cols = [c for c in cleaned_df.columns if c != TARGET_COLUMN]
    X_all_train, X_all_test, y_train, y_test = split_data(
        cleaned_df,
        feature_cols=all_feature_cols,
        target_col=TARGET_COLUMN,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
    )
    defaults = _compute_defaults(X_all_train)

    records: list[dict[str, Any]] = []
    bundles: dict[str, dict[str, Any]] = {}
    predictions_cache: dict[str, list[float]] = {}

    # ------------------------------------------------------------------
    # EXPERIMENT A: Behavioral & Demographic only (NO G1, NO G2)
    # ------------------------------------------------------------------
    exp_a_label = "Experiment A (No G1/G2)"

    # A1. Simple Linear Regression (failures -> G3)
    pipe_a_simple = Pipeline([
        ("prep", build_preprocessor(["failures"], [], scale_numeric=False)),
        ("reg", LinearRegression()),
    ])
    rec, bnd, pred = _fit_and_score_pipeline(
        "Simple Linear Regression (failures)",
        exp_a_label,
        pipe_a_simple,
        X_all_train[["failures"]],
        X_all_test[["failures"]],
        y_train,
        y_test,
        ["failures"],
        [],
        defaults,
    )
    records.append(rec)
    bundles["exp_a_simple"] = bnd
    predictions_cache["exp_a_simple"] = pred.tolist()

    # A2. Multiple Linear Regression (Core 5 behavioral features)
    num_a_core, cat_a_core = get_feature_groups(include_previous_grades=False, mode="core")
    pipe_a_core = Pipeline([
        ("prep", build_preprocessor(num_a_core, cat_a_core, scale_numeric=True)),
        ("reg", LinearRegression()),
    ])
    rec, bnd, pred = _fit_and_score_pipeline(
        "Multiple Linear Regression (Core 5)",
        exp_a_label,
        pipe_a_core,
        X_all_train[num_a_core],
        X_all_test[num_a_core],
        y_train,
        y_test,
        num_a_core,
        cat_a_core,
        defaults,
    )
    records.append(rec)
    bundles["exp_a_core_linear"] = bnd
    predictions_cache["exp_a_core_linear"] = pred.tolist()

    # A3. Multiple Linear Regression (All 30 behavioral + demographic features)
    num_a_full, cat_a_full = get_feature_groups(include_previous_grades=False, mode="full")
    cols_a_full = num_a_full + cat_a_full
    pipe_a_full = Pipeline([
        ("prep", build_preprocessor(num_a_full, cat_a_full, scale_numeric=True)),
        ("reg", LinearRegression()),
    ])
    rec, bnd, pred = _fit_and_score_pipeline(
        "Multiple Linear Regression (Full Behavioral)",
        exp_a_label,
        pipe_a_full,
        X_all_train[cols_a_full],
        X_all_test[cols_a_full],
        y_train,
        y_test,
        num_a_full,
        cat_a_full,
        defaults,
    )
    records.append(rec)
    bundles["exp_a_linear"] = bnd
    predictions_cache["exp_a_linear"] = pred.tolist()

    # A4. Polynomial Regression (Degree 2 on Core 5 behavioral features)
    pipe_a_poly = Pipeline([
        ("prep", build_preprocessor(num_a_core, [], scale_numeric=True)),
        ("poly", PolynomialFeatures(degree=2, include_bias=False)),
        ("reg", LinearRegression()),
    ])
    rec, bnd, pred = _fit_and_score_pipeline(
        "Polynomial Regression (Degree 2, Core 5)",
        exp_a_label,
        pipe_a_poly,
        X_all_train[num_a_core],
        X_all_test[num_a_core],
        y_train,
        y_test,
        num_a_core,
        [],
        defaults,
    )
    records.append(rec)
    bundles["exp_a_poly"] = bnd
    predictions_cache["exp_a_poly"] = pred.tolist()

    # ------------------------------------------------------------------
    # EXPERIMENT B: With Previous Grades (G1, G2 + Behavioral)
    # ------------------------------------------------------------------
    exp_b_label = "Experiment B (With G1/G2)"

    # B1. Simple Linear Regression (G2 -> G3)
    pipe_b_simple = Pipeline([
        ("prep", build_preprocessor(["G2"], [], scale_numeric=False)),
        ("reg", LinearRegression()),
    ])
    rec, bnd, pred = _fit_and_score_pipeline(
        "Simple Linear Regression (G2)",
        exp_b_label,
        pipe_b_simple,
        X_all_train[["G2"]],
        X_all_test[["G2"]],
        y_train,
        y_test,
        ["G2"],
        [],
        defaults,
    )
    records.append(rec)
    bundles["exp_b_simple"] = bnd
    predictions_cache["exp_b_simple"] = pred.tolist()

    # B2. Multiple Linear Regression (Core 5 with G1, G2)
    num_b_core, cat_b_core = get_feature_groups(include_previous_grades=True, mode="core")
    pipe_b_core = Pipeline([
        ("prep", build_preprocessor(num_b_core, cat_b_core, scale_numeric=True)),
        ("reg", LinearRegression()),
    ])
    rec, bnd, pred = _fit_and_score_pipeline(
        "Multiple Linear Regression (Core 5 + G1/G2)",
        exp_b_label,
        pipe_b_core,
        X_all_train[num_b_core],
        X_all_test[num_b_core],
        y_train,
        y_test,
        num_b_core,
        cat_b_core,
        defaults,
    )
    records.append(rec)
    bundles["exp_b_core_linear"] = bnd
    predictions_cache["exp_b_core_linear"] = pred.tolist()

    # B3. Multiple Linear Regression (Full 32 features with G1, G2)
    num_b_full, cat_b_full = get_feature_groups(include_previous_grades=True, mode="full")
    cols_b_full = num_b_full + cat_b_full
    pipe_b_full = Pipeline([
        ("prep", build_preprocessor(num_b_full, cat_b_full, scale_numeric=True)),
        ("reg", LinearRegression()),
    ])
    rec, bnd, pred = _fit_and_score_pipeline(
        "Multiple Linear Regression (Full + G1/G2)",
        exp_b_label,
        pipe_b_full,
        X_all_train[cols_b_full],
        X_all_test[cols_b_full],
        y_train,
        y_test,
        num_b_full,
        cat_b_full,
        defaults,
    )
    records.append(rec)
    bundles["exp_b_linear"] = bnd
    predictions_cache["exp_b_linear"] = pred.tolist()

    # B4. Polynomial Regression (Degree 2 on Core 5 with G1, G2)
    pipe_b_poly = Pipeline([
        ("prep", build_preprocessor(num_b_core, [], scale_numeric=True)),
        ("poly", PolynomialFeatures(degree=2, include_bias=False)),
        ("reg", LinearRegression()),
    ])
    rec, bnd, pred = _fit_and_score_pipeline(
        "Polynomial Regression (Degree 2, Core 5 + G1/G2)",
        exp_b_label,
        pipe_b_poly,
        X_all_train[num_b_core],
        X_all_test[num_b_core],
        y_train,
        y_test,
        num_b_core,
        [],
        defaults,
    )
    records.append(rec)
    bundles["exp_b_poly"] = bnd
    predictions_cache["exp_b_poly"] = pred.tolist()

    # ------------------------------------------------------------------
    # Explicit Natural-Unit Least Squares Equations (for Math Modelling)
    # ------------------------------------------------------------------
    ols_exp_a = fit_least_squares(X_all_train[CORE_BEHAVIORAL_FEATURES], y_train)
    ols_exp_b = fit_least_squares(X_all_train[CORE_WITH_GRADES_FEATURES], y_train)
    poly_g2 = fit_univariate_polynomial(X_all_train["G2"], y_train, degree=2, feature_name="G2")
    poly_study = fit_univariate_polynomial(
        X_all_train["studytime"], y_train, degree=2, feature_name="studytime"
    )

    # Persist standard required filenames + experiment-specific artifacts
    joblib.dump(bundles["exp_b_core_linear"], models_dir / "linear_model.pkl")
    joblib.dump(bundles["exp_b_poly"], models_dir / "polynomial_model.pkl")
    joblib.dump(bundles["exp_a_linear"], models_dir / "experiment_a_linear.pkl")
    joblib.dump(bundles["exp_a_core_linear"], models_dir / "experiment_a_core_linear.pkl")
    joblib.dump(bundles["exp_a_poly"], models_dir / "experiment_a_poly.pkl")
    joblib.dump(bundles["exp_b_linear"], models_dir / "experiment_b_linear.pkl")

    comparison_df = build_comparison_table(records)

    summary = {
        "random_seed": RANDOM_SEED,
        "test_size": TEST_SIZE,
        "total_records": int(len(cleaned_df)),
        "train_records": int(len(X_all_train)),
        "test_records": int(len(X_all_test)),
        "comparison": comparison_df.to_dict(orient="records"),
        "ols_equations": {
            "experiment_a_core": {
                "features": ols_exp_a.feature_names,
                "intercept": round(ols_exp_a.intercept, 6),
                "coefficients": {k: round(v, 6) for k, v in ols_exp_a.coefficients.items()},
                "sse_train": round(ols_exp_a.sse_train, 4),
                "residual_std_error": round(ols_exp_a.residual_std_error, 4),
                "condition_number": round(ols_exp_a.condition_number, 4),
                "normal_eq_max_diff": ols_exp_a.normal_eq_max_diff,
                "equation": ols_exp_a.equation_str,
            },
            "experiment_b_core": {
                "features": ols_exp_b.feature_names,
                "intercept": round(ols_exp_b.intercept, 6),
                "coefficients": {k: round(v, 6) for k, v in ols_exp_b.coefficients.items()},
                "sse_train": round(ols_exp_b.sse_train, 4),
                "residual_std_error": round(ols_exp_b.residual_std_error, 4),
                "condition_number": round(ols_exp_b.condition_number, 4),
                "normal_eq_max_diff": ols_exp_b.normal_eq_max_diff,
                "equation": ols_exp_b.equation_str,
            },
        },
        "univariate_polynomials": {
            "G2": poly_g2,
            "studytime": poly_study,
        },
        "test_actual": y_test.tolist(),
        "test_predictions": predictions_cache,
    }

    with (models_dir / "training_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


if __name__ == "__main__":
    result = train_all_models()
    print("=== Model Comparison (80:20 Split, seed=42) ===")
    df_comp = pd.DataFrame(result["comparison"])
    print(df_comp.to_string(index=False))
    print("\nExperiment A Core Equation:")
    print(" ", result["ols_equations"]["experiment_a_core"]["equation"])
    print("\nExperiment B Core Equation:")
    print(" ", result["ols_equations"]["experiment_b_core"]["equation"])
