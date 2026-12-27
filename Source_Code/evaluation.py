"""Regression evaluation metrics implemented from first principles.

Implements:
- MAE  = (1/n) * sum(|Y_i - Y_hat_i|)
- MSE  = (1/n) * sum((Y_i - Y_hat_i)^2)
- RMSE = sqrt(MSE)
- R^2  = 1 - SS_res / SS_tot
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def calculate_mae(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> float:
    """Mean Absolute Error: (1/n) * sum(|Y_i - Y_hat_i|)."""
    yt = np.asarray(y_true, dtype=float).ravel()
    yp = np.asarray(y_pred, dtype=float).ravel()
    return float(np.mean(np.abs(yt - yp)))


def calculate_mse(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> float:
    """Mean Squared Error: (1/n) * sum((Y_i - Y_hat_i)^2)."""
    yt = np.asarray(y_true, dtype=float).ravel()
    yp = np.asarray(y_pred, dtype=float).ravel()
    return float(np.mean((yt - yp) ** 2))


def calculate_rmse(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> float:
    """Root Mean Squared Error: sqrt(MSE)."""
    return float(np.sqrt(calculate_mse(y_true, y_pred)))


def calculate_sse(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> float:
    """Sum of Squared Errors (Residual Sum of Squares): sum((Y_i - Y_hat_i)^2)."""
    yt = np.asarray(y_true, dtype=float).ravel()
    yp = np.asarray(y_pred, dtype=float).ravel()
    return float(np.sum((yt - yp) ** 2))


def calculate_r2(y_true: np.ndarray | pd.Series, y_pred: np.ndarray | pd.Series) -> float:
    """Coefficient of Determination: R^2 = 1 - SS_res / SS_tot."""
    yt = np.asarray(y_true, dtype=float).ravel()
    yp = np.asarray(y_pred, dtype=float).ravel()
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - np.mean(yt)) ** 2))
    if ss_tot == 0.0:
        return 0.0
    return float(1.0 - (ss_res / ss_tot))


def evaluate_regression(
    y_true: np.ndarray | pd.Series,
    y_pred: np.ndarray | pd.Series,
) -> dict[str, float]:
    """Return a dictionary of all core regression evaluation metrics."""
    return {
        "MAE": round(calculate_mae(y_true, y_pred), 4),
        "MSE": round(calculate_mse(y_true, y_pred), 4),
        "RMSE": round(calculate_rmse(y_true, y_pred), 4),
        "R2": round(calculate_r2(y_true, y_pred), 4),
        "SSE": round(calculate_sse(y_true, y_pred), 4),
    }


def build_comparison_table(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Format a list of model metric dictionaries into a clean comparison DataFrame."""
    df = pd.DataFrame(records)
    if "R2" in df.columns:
        df = df.sort_values(by=["Experiment", "R2"], ascending=[True, False]).reset_index(drop=True)
    return df
