"""Input validation and real-model prediction interface.

Loads trained Scikit-learn model bundles from Models/, validates every input
parameter against the UCI schema, prevents crashes on invalid/missing data,
and returns predictions on the valid 0-20 UCI G3 scale alongside transparent
uncertainty intervals.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from Source_Code.data_preprocessing import ALLOWED_CATEGORIES, VALUE_BOUNDS

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "Models"

MODEL_REGISTRY: dict[str, Path] = {
    "linear_exp_b_core": MODELS_DIR / "linear_model.pkl",
    "polynomial_exp_b": MODELS_DIR / "polynomial_model.pkl",
    "linear_exp_b_full": MODELS_DIR / "experiment_b_linear.pkl",
    "linear_exp_a_core": MODELS_DIR / "experiment_a_core_linear.pkl",
    "linear_exp_a_full": MODELS_DIR / "experiment_a_linear.pkl",
    "polynomial_exp_a": MODELS_DIR / "experiment_a_poly.pkl",
}


def load_model_bundle(model_path_or_key: str | Path = "linear_exp_b_core") -> dict[str, Any]:
    """Load a persisted model bundle by registry key or filesystem path."""
    key_str = str(model_path_or_key)
    path = MODEL_REGISTRY[key_str] if key_str in MODEL_REGISTRY else Path(model_path_or_key)
    if not path.exists():
        raise FileNotFoundError(
            f"Trained model file not found at '{path}'. "
            "Run 'python3 -m Source_Code.train_model' first."
        )
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or "pipeline" not in bundle:
        raise ValueError(f"Invalid model bundle format in '{path}'.")
    return bundle


def validate_inputs(
    user_inputs: dict[str, Any],
    required_columns: list[str],
    default_values: dict[str, Any] | None = None,
    allow_optional_defaults: bool = False,
) -> pd.DataFrame:
    """Validate input dictionary types, missingness, and UCI domain bounds.

    Returns a single-row DataFrame ordered to match `required_columns`.
    """
    if not isinstance(user_inputs, dict) or len(user_inputs) == 0:
        raise ValueError("Input payload must be a non-empty dictionary of student attributes.")

    validated: dict[str, Any] = {}
    for col in required_columns:
        if col not in user_inputs or user_inputs[col] is None:
            if allow_optional_defaults and default_values and col in default_values:
                validated[col] = default_values[col]
                continue
            raise ValueError(f"Missing required input feature: '{col}'.")

        raw_val = user_inputs[col]

        if col in VALUE_BOUNDS:
            if isinstance(raw_val, bool):
                raise ValueError(f"Invalid numeric value for '{col}': boolean is not allowed.")
            try:
                num_val = float(raw_val)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid numeric value for '{col}': {raw_val!r}.") from exc

            if math.isnan(num_val) or math.isinf(num_val):
                raise ValueError(f"Feature '{col}' cannot be NaN or infinite.")

            low, high = VALUE_BOUNDS[col]
            if num_val < low or num_val > high:
                raise ValueError(
                    f"Value for '{col}' ({num_val}) is outside the valid UCI range [{low}, {high}]."
                )
            validated[col] = num_val

        elif col in ALLOWED_CATEGORIES:
            str_val = str(raw_val).strip()
            allowed = ALLOWED_CATEGORIES[col]
            if str_val not in allowed:
                raise ValueError(
                    f"Invalid category '{str_val}' for '{col}'. Allowed values: {allowed}."
                )
            validated[col] = str_val
        else:
            validated[col] = raw_val

    return pd.DataFrame([validated], columns=required_columns)


def predict_student_grade(
    user_inputs: dict[str, Any],
    model_key_or_path: str | Path = "linear_exp_b_core",
    allow_optional_defaults: bool = False,
) -> dict[str, Any]:
    """Validate inputs, apply the trained pipeline, and predict final G3 grade (0-20)."""
    bundle = load_model_bundle(model_key_or_path)
    required_cols: list[str] = bundle["feature_columns"]
    defaults: dict[str, Any] = bundle.get("default_values", {})

    input_df = validate_inputs(
        user_inputs=user_inputs,
        required_columns=required_cols,
        default_values=defaults,
        allow_optional_defaults=allow_optional_defaults,
    )

    pipeline = bundle["pipeline"]
    raw_pred = float(pipeline.predict(input_df)[0])
    # Final UCI G3 marks are bounded on [0, 20].
    clipped_pred = float(np.clip(raw_pred, 0.0, 20.0))

    rse = float(bundle.get("residual_std_error", 0.0))
    margin_95 = 1.96 * rse
    interval_low = float(np.clip(clipped_pred - margin_95, 0.0, 20.0))
    interval_high = float(np.clip(clipped_pred + margin_95, 0.0, 20.0))

    return {
        "predicted_grade": round(clipped_pred, 2),
        "raw_prediction": round(raw_pred, 4),
        "was_clipped": raw_pred < 0.0 or raw_pred > 20.0,
        "model_name": bundle["model_name"],
        "experiment": bundle["experiment"],
        "residual_std_error": round(rse, 4),
        "confidence_interval_95": (round(interval_low, 2), round(interval_high, 2)),
        "uncertainty_note": (
            "Approximate 95% prediction interval (±1.96 * training residual standard error) "
            "assuming homoscedastic, normally distributed residuals."
        ),
        "validated_inputs": input_df.iloc[0].to_dict(),
        "model_metrics": bundle["metrics"],
    }


def predict_batch_dataframe(
    df_batch: pd.DataFrame,
    model_key_or_path: str | Path = "linear_exp_b_core",
    allow_optional_defaults: bool = True,
    column_mapping: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Validate and predict final G3 grades row-by-row for an uploaded CSV DataFrame.

    Args:
        df_batch: Input DataFrame of student records.
        model_key_or_path: Registered model key or path to .pkl bundle.
        allow_optional_defaults: Fill omitted non-core columns with training defaults.
        column_mapping: Optional mapping {model_feature_name: csv_column_name} when
            an uploaded CSV uses custom column names.
    """
    if df_batch.empty:
        raise ValueError("Uploaded batch CSV contains no rows.")

    bundle = load_model_bundle(model_key_or_path)
    required_cols: list[str] = bundle["feature_columns"]
    core_cols = [c for c in ["studytime", "failures", "absences"] if c in required_cols]
    if "G1" in required_cols:
        core_cols.extend(["G1", "G2"])
    elif "goout" in required_cols and "health" in required_cols:
        core_cols.extend(["goout", "health"])

    mapping = column_mapping or {}
    working_df = df_batch.copy()
    for model_feat, csv_col in mapping.items():
        if csv_col in df_batch.columns:
            working_df[model_feat] = df_batch[csv_col]

    missing_core = [c for c in core_cols if c not in working_df.columns]
    if missing_core:
        raise ValueError(
            f"Uploaded CSV is missing required input columns for {bundle['model_name']}: {missing_core}"
        )

    out_rows: list[dict[str, Any]] = []
    for idx in range(len(working_df)):
        orig_dict = {k: (None if pd.isna(v) else v) for k, v in df_batch.iloc[idx].to_dict().items()}
        model_dict = {k: (None if pd.isna(v) else v) for k, v in working_df.iloc[idx].to_dict().items()}
        try:
            res = predict_student_grade(
                model_dict,
                model_key_or_path=model_key_or_path,
                allow_optional_defaults=allow_optional_defaults,
            )
            low_ci, high_ci = res["confidence_interval_95"]
            out_rows.append(
                {
                    **orig_dict,
                    "Predicted_G3": res["predicted_grade"],
                    "Interval_95_Low": low_ci,
                    "Interval_95_High": high_ci,
                    "Status": "OK",
                }
            )
        except ValueError as err:
            out_rows.append(
                {
                    **orig_dict,
                    "Predicted_G3": np.nan,
                    "Interval_95_Low": np.nan,
                    "Interval_95_High": np.nan,
                    "Status": f"Invalid row {idx + 1}: {err}",
                }
            )

    return pd.DataFrame(out_rows)


def predict_from_custom_dataset(
    train_df: pd.DataFrame,
    target_col: str,
    feature_cols: list[str],
    predict_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Train a leakage-free LinearRegression pipeline on a custom CSV and predict new rows."""
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LinearRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    if not feature_cols:
        raise ValueError("Select at least one predictor column.")
    if target_col in feature_cols:
        raise ValueError("Target column cannot be in predictor columns.")

    clean_train = train_df[feature_cols + [target_col]].apply(pd.to_numeric, errors="coerce").dropna(subset=[target_col])
    if len(clean_train) < len(feature_cols) + 3:
        raise ValueError("Not enough valid numeric training rows in the uploaded dataset.")

    X_tr = clean_train[feature_cols]
    y_tr = clean_train[target_col].to_numpy(dtype=float)

    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("reg", LinearRegression()),
    ])
    pipe.fit(X_tr, y_tr)
    y_hat_tr = pipe.predict(X_tr)
    sse = float(np.sum((y_tr - y_hat_tr) ** 2))
    dof = max(len(y_tr) - len(feature_cols) - 1, 1)
    rse = float(np.sqrt(sse / dof))

    missing_pred_cols = [c for c in feature_cols if c not in predict_df.columns]
    if missing_pred_cols:
        raise ValueError(f"Prediction CSV is missing predictor columns: {missing_pred_cols}")

    X_new = predict_df[feature_cols].apply(pd.to_numeric, errors="coerce")
    valid_mask = ~X_new.isna().any(axis=1)

    preds = np.full(len(predict_df), np.nan, dtype=float)
    if valid_mask.any():
        preds[valid_mask.to_numpy()] = pipe.predict(X_new[valid_mask])

    out = predict_df.copy()
    pred_col_name = f"Predicted_{target_col}"
    out[pred_col_name] = np.round(preds, 2)
    out["Interval_95_Low"] = np.round(preds - 1.96 * rse, 2)
    out["Interval_95_High"] = np.round(preds + 1.96 * rse, 2)
    out["Status"] = np.where(valid_mask, "OK", "Missing or non-numeric predictor values")

    ss_tot = float(np.sum((y_tr - np.mean(y_tr)) ** 2))
    r2_tr = float(1.0 - sse / ss_tot) if ss_tot > 0 else 0.0
    return out, {"train_r2": round(r2_tr, 4), "rse": round(rse, 4), "train_rows": int(len(clean_train))}
