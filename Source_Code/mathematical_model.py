"""Mathematical modelling foundations: OLS, Normal Equation, Polynomials, and Correlation.

Implements:
1. Multiple Linear Regression via numerically stable Least Squares (QR/SVD)
   minimizing SSE = sum((Y_i - Y_hat_i)^2), alongside Normal Equation diagnostics.
2. Univariate & Quadratic Polynomial Regression (Y = b0 + b1*X + b2*X^2).
3. Pearson Correlation Analysis (r and p-values) and correlation matrices.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats


@dataclass
class LeastSquaresResult:
    """Container for an Ordinary Least Squares (OLS) mathematical fit."""

    feature_names: list[str]
    intercept: float
    coefficients: dict[str, float]
    sse_train: float
    residual_std_error: float
    condition_number: float
    equation_str: str
    normal_eq_max_diff: float | None


def fit_least_squares(
    X: pd.DataFrame | np.ndarray,
    y: pd.Series | np.ndarray,
    feature_names: list[str] | None = None,
) -> LeastSquaresResult:
    """Estimate regression parameters by minimizing Sum of Squared Errors (SSE).

    Uses np.linalg.lstsq (SVD-based QR/pseudoinverse solver) rather than direct
    matrix inversion (X^T X)^(-1) X^T Y so collinear features remain numerically
    stable. Also checks agreement with the Normal Equation when X^T X is
    well-conditioned.
    """
    if isinstance(X, pd.DataFrame):
        if feature_names is None:
            feature_names = list(X.columns)
        X_arr = X.to_numpy(dtype=float)
    else:
        X_arr = np.asarray(X, dtype=float)
        if feature_names is None:
            feature_names = [f"X{i + 1}" for i in range(X_arr.shape[1])]

    y_arr = np.asarray(y, dtype=float).ravel()
    n_samples, n_features = X_arr.shape

    if n_samples != y_arr.shape[0]:
        raise ValueError("X and y must contain the same number of samples.")
    if n_samples <= n_features + 1:
        raise ValueError("Insufficient samples relative to number of predictors.")

    # Prepend column of 1s for the intercept term (beta_0 = a)
    ones = np.ones((n_samples, 1), dtype=float)
    X_design = np.hstack([ones, X_arr])

    # Numerically stable Least Squares solution minimizing ||y - X_design @ beta||_2^2
    beta, _, rank, _ = np.linalg.lstsq(X_design, y_arr, rcond=None)
    cond_num = float(np.linalg.cond(X_design))

    # Compare with explicit Normal Equation beta = (X^T X)^(-1) X^T Y if full rank
    normal_eq_diff: float | None = None
    if rank == X_design.shape[1] and cond_num < 1e10:
        xtx = X_design.T @ X_design
        beta_normal = np.linalg.solve(xtx, X_design.T @ y_arr)
        normal_eq_diff = float(np.max(np.abs(beta - beta_normal)))

    y_hat = X_design @ beta
    residuals = y_arr - y_hat
    sse = float(np.sum(residuals ** 2))
    dof = max(n_samples - n_features - 1, 1)
    rse = float(np.sqrt(sse / dof))

    intercept = float(beta[0])
    coef_map = {name: float(val) for name, val in zip(feature_names, beta[1:])}

    terms = [f"{intercept:.4f}"]
    for name, val in coef_map.items():
        sign = "+" if val >= 0 else "-"
        terms.append(f"{sign} {abs(val):.4f}*{name}")
    equation_str = "G3 = " + " ".join(terms)

    return LeastSquaresResult(
        feature_names=feature_names,
        intercept=intercept,
        coefficients=coef_map,
        sse_train=sse,
        residual_std_error=rse,
        condition_number=cond_num,
        equation_str=equation_str,
        normal_eq_max_diff=normal_eq_diff,
    )


def predict_from_least_squares(
    result: LeastSquaresResult,
    X: pd.DataFrame | np.ndarray,
) -> np.ndarray:
    """Predict target values using a fitted LeastSquaresResult."""
    if isinstance(X, pd.DataFrame):
        X_arr = X[result.feature_names].to_numpy(dtype=float)
    else:
        X_arr = np.asarray(X, dtype=float)
    coef_vec = np.array([result.coefficients[name] for name in result.feature_names], dtype=float)
    return result.intercept + X_arr @ coef_vec


def fit_univariate_polynomial(
    x: pd.Series | np.ndarray,
    y: pd.Series | np.ndarray,
    degree: int = 2,
    feature_name: str = "X",
) -> dict[str, Any]:
    """Fit Y = b0 + b1*X + b2*X^2 (+ ...) via numerically stable least squares."""
    if degree < 1:
        raise ValueError("Polynomial degree must be >= 1.")

    x_arr = np.asarray(x, dtype=float).ravel()
    y_arr = np.asarray(y, dtype=float).ravel()

    # Build Vandermonde design matrix [1, X, X^2, ..., X^degree]
    X_poly = np.column_stack([x_arr ** p for p in range(degree + 1)])
    beta, _, _, _ = np.linalg.lstsq(X_poly, y_arr, rcond=None)

    y_hat = X_poly @ beta
    sse = float(np.sum((y_arr - y_hat) ** 2))

    terms = [f"{beta[0]:.4f}"]
    for power in range(1, degree + 1):
        val = float(beta[power])
        sign = "+" if val >= 0 else "-"
        var_part = feature_name if power == 1 else f"{feature_name}^{power}"
        terms.append(f"{sign} {abs(val):.4f}*{var_part}")

    return {
        "feature_name": feature_name,
        "degree": degree,
        "coefficients": [float(b) for b in beta],
        "sse": sse,
        "equation": "G3 = " + " ".join(terms),
    }


def _interpret_correlation(r: float) -> str:
    """Return a plain-language strength and direction label for Pearson r."""
    abs_r = abs(r)
    direction = "positive" if r >= 0 else "negative"
    if abs_r >= 0.70:
        strength = "Strong"
    elif abs_r >= 0.40:
        strength = "Moderate"
    elif abs_r >= 0.20:
        strength = "Weak"
    else:
        strength = "Very weak / negligible"
    return f"{strength} {direction}"


def compute_correlation_analysis(
    df: pd.DataFrame,
    target_col: str = "G3",
    features: list[str] | None = None,
) -> dict[str, Any]:
    """Compute Pearson correlation coefficients, p-values, and full correlation matrix."""
    if features is None:
        features = [
            "studytime",
            "G1",
            "G2",
            "absences",
            "failures",
            "goout",
            "health",
            "Medu",
            "Fedu",
            "age",
            "Dalc",
            "Walc",
        ]

    available_features = [col for col in features if col in df.columns]
    rows: list[dict[str, Any]] = []

    target_vals = pd.to_numeric(df[target_col], errors="coerce")
    for feat in available_features:
        feat_vals = pd.to_numeric(df[feat], errors="coerce")
        valid = feat_vals.notna() & target_vals.notna()
        r_val, p_val = stats.pearsonr(feat_vals[valid], target_vals[valid])
        rows.append(
            {
                "Feature": feat,
                "Pearson_r": float(r_val),
                "p_value": float(p_val),
                "Statistically_Significant_p05": bool(p_val < 0.05),
                "Interpretation": _interpret_correlation(float(r_val)),
            }
        )

    summary_df = pd.DataFrame(rows).sort_values(
        by="Pearson_r", key=lambda s: s.abs(), ascending=False
    ).reset_index(drop=True)

    matrix_cols = available_features + ([target_col] if target_col not in available_features else [])
    corr_matrix = df[matrix_cols].apply(pd.to_numeric, errors="coerce").corr(method="pearson")

    return {
        "summary": summary_df,
        "matrix": corr_matrix,
    }
