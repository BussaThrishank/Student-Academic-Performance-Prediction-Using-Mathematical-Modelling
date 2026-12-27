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
) -> pd.DataFrame:
    """Validate and predict final G3 grades row-by-row for an uploaded CSV DataFrame."""
    if df_batch.empty:
        raise ValueError("Uploaded batch CSV contains no rows.")

    bundle = load_model_bundle(model_key_or_path)
    required_cols: list[str] = bundle["feature_columns"]
    core_cols = [c for c in ["studytime", "failures", "absences"] if c in required_cols]
    if "G1" in required_cols:
        core_cols.extend(["G1", "G2"])

    missing_core = [c for c in core_cols if c not in df_batch.columns]
    if missing_core:
        raise ValueError(
            f"Uploaded CSV is missing required input columns for {bundle['model_name']}: {missing_core}"
        )

    out_rows: list[dict[str, Any]] = []
    for idx, row in df_batch.iterrows():
        row_dict = {k: (None if pd.isna(v) else v) for k, v in row.to_dict().items()}
        try:
            res = predict_student_grade(
                row_dict,
                model_key_or_path=model_key_or_path,
                allow_optional_defaults=allow_optional_defaults,
            )
            low_ci, high_ci = res["confidence_interval_95"]
            out_rows.append(
                {
                    **row_dict,
                    "Predicted_G3": res["predicted_grade"],
                    "Interval_95_Low": low_ci,
                    "Interval_95_High": high_ci,
                    "Status": "OK",
                }
            )
        except ValueError as err:
            out_rows.append(
                {
                    **row_dict,
                    "Predicted_G3": np.nan,
                    "Interval_95_Low": np.nan,
                    "Interval_95_High": np.nan,
                    "Status": f"Invalid row {idx + 1}: {err}",
                }
            )

    return pd.DataFrame(out_rows)
