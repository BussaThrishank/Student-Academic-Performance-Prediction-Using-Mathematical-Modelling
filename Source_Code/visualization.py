"""Publication-quality visualization suite for Student Academic Performance.

Generates and saves all 10 required analytical, mathematical, and evaluation
charts into the Graphs/ directory.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from Source_Code.data_preprocessing import RAW_DATA_PATH, clean_dataset, load_dataset
from Source_Code.mathematical_model import (
    compute_correlation_analysis,
    fit_univariate_polynomial,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GRAPHS_DIR = PROJECT_ROOT / "Graphs"
MODELS_DIR = PROJECT_ROOT / "Models"

sns.set_theme(style="whitegrid", context="notebook")


def _save_fig(fig: plt.Figure, filename: str, graphs_dir: Path) -> Path:
    out_path = graphs_dir / filename
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_graphs(
    raw_path: Path = RAW_DATA_PATH,
    models_dir: Path = MODELS_DIR,
    graphs_dir: Path = GRAPHS_DIR,
) -> list[Path]:
    """Generate and save all 10 project graphs into Graphs/."""
    graphs_dir = Path(graphs_dir)
    graphs_dir.mkdir(parents=True, exist_ok=True)

    df = clean_dataset(load_dataset(raw_path, auto_download=False))
    summary_path = Path(models_dir) / "training_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(
            "training_summary.json not found. Run 'python3 -m Source_Code.train_model' first."
        )
    with summary_path.open("r", encoding="utf-8") as f:
        summary = json.load(f)

    saved: list[Path] = []

    # 1. Study time vs final examination grade
    fig, ax = plt.subplots(figsize=(8, 5))
    study_labels = {1: "1 (<2h)", 2: "2 (2-5h)", 3: "3 (5-10h)", 4: "4 (>10h)"}
    plot_df = df.copy()
    plot_df["study_label"] = plot_df["studytime"].map(study_labels)
    order = [study_labels[i] for i in [1, 2, 3, 4]]
    sns.boxplot(data=plot_df, x="study_label", y="G3", order=order, palette="Blues", ax=ax, hue="study_label", legend=False)
    sns.stripplot(data=plot_df, x="study_label", y="G3", order=order, color="#1f2937", alpha=0.35, size=3.5, ax=ax)
    ax.set_title("Weekly Study Time vs Final Examination Grade (G3)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Weekly Study Time Category")
    ax.set_ylabel("Final Grade G3 (0-20)")
    saved.append(_save_fig(fig, "01_study_time_vs_final_grade.png", graphs_dir))

    # 2. Previous grades (G1 and G2) vs final grade
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for idx, col in enumerate(["G1", "G2"]):
        sns.regplot(
            data=df,
            x=col,
            y="G3",
            ax=axes[idx],
            scatter_kws={"alpha": 0.55, "color": "#2563eb" if idx == 0 else "#0d9488"},
            line_kws={"color": "#dc2626", "linewidth": 2, "label": "Linear Trend"},
        )
        r_val = df[col].corr(df["G3"])
        axes[idx].set_title(f"{col} vs Final Grade G3 (r = {r_val:.3f})", fontsize=12, fontweight="bold")
        axes[idx].set_xlabel(f"{col} Grade (0-20)")
        axes[idx].set_ylabel("Final Grade G3 (0-20)" if idx == 0 else "")
        axes[idx].legend()
    fig.suptitle("Previous Examination Grades vs Final Grade (G3)", fontsize=14, fontweight="bold", y=1.02)
    saved.append(_save_fig(fig, "02_previous_grade_vs_final_grade.png", graphs_dir))

    # 3. Absences vs final grade (Note: Attendance % is not in UCI dataset; absences is inverse proxy)
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.regplot(
        data=df,
        x="absences",
        y="G3",
        ax=ax,
        scatter_kws={"alpha": 0.55, "color": "#7c3aed"},
        line_kws={"color": "#dc2626", "linewidth": 2, "label": "Linear Fit"},
    )
    ax.set_title(
        "School Absences vs Final Grade (G3) — Attendance Proxy",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel("Number of School Absences (UCI does not record Attendance %)")
    ax.set_ylabel("Final Grade G3 (0-20)")
    ax.legend()
    saved.append(_save_fig(fig, "03_absences_vs_final_grade.png", graphs_dir))

    # 4. Correlation heatmap
    corr_res = compute_correlation_analysis(df)
    corr_mat = corr_res["matrix"]
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        corr_mat,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        vmin=-1,
        vmax=1,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Pearson Correlation Matrix of Student Academic Variables", fontsize=13, fontweight="bold")
    ax.set_xlabel("Variables")
    ax.set_ylabel("Variables")
    saved.append(_save_fig(fig, "04_correlation_heatmap.png", graphs_dir))

    # 5. Actual vs Predicted grades (Experiment A vs Experiment B)
    y_actual = np.array(summary["test_actual"], dtype=float)
    y_pred_a = np.array(summary["test_predictions"]["exp_a_linear"], dtype=float)
    y_pred_b = np.array(summary["test_predictions"]["exp_b_core_linear"], dtype=float)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
    for ax_i, preds, title, color in [
        (axes[0], y_pred_a, "Experiment A: Behavioral Only (No G1/G2)", "#ea580c"),
        (axes[1], y_pred_b, "Experiment B: Core + Previous Grades (G1/G2)", "#16a34a"),
    ]:
        ax_i.scatter(y_actual, preds, alpha=0.65, color=color, edgecolors="white", s=50, label="Test Students")
        ax_i.plot([0, 20], [0, 20], "k--", linewidth=1.5, label="Ideal (Actual = Predicted)")
        ax_i.set_xlim(-0.5, 20.5)
        ax_i.set_ylim(-1.0, 21.0)
        ax_i.set_title(title, fontsize=11, fontweight="bold")
        ax_i.set_xlabel("Actual Final Grade G3 (0-20)")
        ax_i.set_ylabel("Predicted Final Grade G3 (0-20)" if ax_i is axes[0] else "")
        ax_i.legend()
    fig.suptitle("Actual vs Predicted Final Grades (Test Set, n = 79)", fontsize=14, fontweight="bold", y=1.02)
    saved.append(_save_fig(fig, "05_actual_vs_predicted.png", graphs_dir))

    # 6. Regression line graph (Linear vs Degree-2 Polynomial on G2 -> G3)
    fig, ax = plt.subplots(figsize=(8.5, 5.5))
    x_g2 = df["G2"].to_numpy(dtype=float)
    y_g3 = df["G3"].to_numpy(dtype=float)
    ax.scatter(x_g2, y_g3, alpha=0.45, color="#475569", label="Observed Students (n=395)")

    x_grid = np.linspace(x_g2.min(), x_g2.max(), 200)
    lin_fit = fit_univariate_polynomial(x_g2, y_g3, degree=1, feature_name="G2")
    poly_fit = fit_univariate_polynomial(x_g2, y_g3, degree=2, feature_name="G2")
    b0_l, b1_l = lin_fit["coefficients"]
    b0_p, b1_p, b2_p = poly_fit["coefficients"]
    ax.plot(x_grid, b0_l + b1_l * x_grid, color="#2563eb", linewidth=2.2, label="Linear Regression (Deg 1)")
    ax.plot(
        x_grid,
        b0_p + b1_p * x_grid + b2_p * (x_grid ** 2),
        color="#dc2626",
        linestyle="--",
        linewidth=2.2,
        label="Polynomial Regression (Deg 2)",
    )
    ax.set_title("Linear vs Quadratic Polynomial Regression Line (G2 -> G3)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Second Period Grade G2 (0-20)")
    ax.set_ylabel("Final Grade G3 (0-20)")
    ax.legend()
    saved.append(_save_fig(fig, "06_regression_line_graph.png", graphs_dir))

    # 7. Residual distribution (Experiment B Multiple Linear Regression)
    residuals_b = y_actual - y_pred_b
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    sns.histplot(residuals_b, kde=True, bins=16, color="#0284c7", ax=axes[0])
    axes[0].axvline(0, color="#dc2626", linestyle="--", linewidth=1.5, label="Zero Residual")
    axes[0].set_title("Residual Distribution (Experiment B)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Residual (Actual G3 - Predicted G3)")
    axes[0].set_ylabel("Frequency")
    axes[0].legend()

    axes[1].scatter(y_pred_b, residuals_b, alpha=0.65, color="#0284c7", edgecolors="white")
    axes[1].axhline(0, color="#dc2626", linestyle="--", linewidth=1.5, label="Zero Error Line")
    axes[1].set_title("Residuals vs Predicted Values", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Predicted Final Grade G3")
    axes[1].set_ylabel("Residual (Actual - Predicted)")
    axes[1].legend()
    saved.append(_save_fig(fig, "07_residual_distribution.png", graphs_dir))

    # 8. Model comparison chart (RMSE and R2 across models)
    comp_df = pd.DataFrame(summary["comparison"])
    comp_df["Short_Label"] = (
        comp_df["Experiment"].str.replace("Experiment ", "Exp ").str.replace(" (No G1/G2)", "").str.replace(" (With G1/G2)", "")
        + ": "
        + comp_df["Model"]
    )
    fig, axes = plt.subplots(1, 2, figsize=(15, 6.2), sharey=True)
    sns.barplot(data=comp_df, y="Short_Label", x="RMSE", hue="Experiment", ax=axes[0], palette="Set2", dodge=False)
    axes[0].set_title("Test RMSE by Model (Lower is Better)", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Root Mean Squared Error (RMSE)")
    axes[0].set_ylabel("Model")
    if axes[0].get_legend() is not None:
        axes[0].get_legend().remove()

    sns.barplot(data=comp_df, y="Short_Label", x="R2", hue="Experiment", ax=axes[1], palette="Set2", dodge=False)
    axes[1].set_title("Test R² by Model (Higher is Better)", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Coefficient of Determination (R²)")
    axes[1].set_ylabel("")
    axes[1].tick_params(axis="y", left=False, labelleft=False)
    axes[1].axvline(0, color="#475569", linewidth=1)
    axes[1].legend(title="Experiment", loc="lower right")
    fig.subplots_adjust(wspace=0.08)
    fig.suptitle("Model Performance Comparison (80:20 Train-Test Split)", fontsize=14, fontweight="bold", y=0.98)
    saved.append(_save_fig(fig, "08_model_comparison.png", graphs_dir))

    # 9. Feature importance / standardized regression coefficients
    bundle_b = joblib.load(Path(models_dir) / "linear_model.pkl")
    pipe_b = bundle_b["pipeline"]
    feature_names_b = bundle_b["feature_columns"]
    coefs_b = pipe_b.named_steps["reg"].coef_

    bundle_a = joblib.load(Path(models_dir) / "experiment_a_core_linear.pkl")
    pipe_a = bundle_a["pipeline"]
    feature_names_a = bundle_a["feature_columns"]
    coefs_a = pipe_a.named_steps["reg"].coef_

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax_i, f_names, coefs, title in [
        (axes[0], feature_names_a, coefs_a, "Experiment A (Standardized Coefficients)"),
        (axes[1], feature_names_b, coefs_b, "Experiment B (Standardized Coefficients)"),
    ]:
        coef_df = pd.DataFrame({"Feature": f_names, "Coefficient": coefs}).sort_values("Coefficient")
        colors = ["#dc2626" if c < 0 else "#16a34a" for c in coef_df["Coefficient"]]
        ax_i.barh(coef_df["Feature"], coef_df["Coefficient"], color=colors)
        ax_i.axvline(0, color="#334155", linewidth=1)
        ax_i.set_title(title, fontsize=11.5, fontweight="bold")
        ax_i.set_xlabel("Standardized Coefficient (Effect per 1 SD)")
        ax_i.set_ylabel("Feature" if ax_i is axes[0] else "")
    fig.subplots_adjust(wspace=0.25)
    fig.suptitle("Regression Coefficients (Standardized Feature Importance)", fontsize=13.5, fontweight="bold", y=1.02)
    saved.append(_save_fig(fig, "09_feature_coefficients.png", graphs_dir))

    # 10. Student performance distribution (G1, G2, G3)
    fig, ax = plt.subplots(figsize=(9, 5))
    melted = df[["G1", "G2", "G3"]].melt(var_name="Assessment_Period", value_name="Grade")
    sns.histplot(
        data=melted,
        x="Grade",
        hue="Assessment_Period",
        multiple="dodge",
        bins=21,
        palette=["#3b82f6", "#10b981", "#f59e0b"],
        ax=ax,
    )
    ax.set_title("Student Grade Distribution Across Assessment Periods (G1, G2, G3)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Examination Grade (0-20 Scale)")
    ax.set_ylabel("Number of Students")
    saved.append(_save_fig(fig, "10_student_performance_distribution.png", graphs_dir))

    return saved


if __name__ == "__main__":
    paths = generate_all_graphs()
    print(f"Generated {len(paths)} graphs:")
    for p in paths:
        print(" -", p.name)
