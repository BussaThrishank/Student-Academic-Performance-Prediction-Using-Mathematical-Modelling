"""STUDENT PERFORMANCE ANALYTICS — Interactive Streamlit Dashboard.

BTech 2nd-Year CSE Academic Project:
Student Academic Performance Prediction Using Mathematical Modelling.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from Source_Code.data_preprocessing import (
    ALLOWED_CATEGORIES,
    CORE_BEHAVIORAL_FEATURES,
    CORE_WITH_GRADES_FEATURES,
    PROCESSED_DATA_PATH,
    RAW_DATA_PATH,
    clean_dataset,
    inspect_dataset,
    load_dataset,
)
from Source_Code.mathematical_model import (
    compute_correlation_analysis,
    fit_univariate_polynomial,
)
from Source_Code.prediction import MODEL_REGISTRY, load_model_bundle, predict_student_grade

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "Models"
GRAPHS_DIR = PROJECT_ROOT / "Graphs"

st.set_page_config(
    page_title="STUDENT PERFORMANCE ANALYTICS",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

ATTRIBUTE_DESCRIPTIONS: dict[str, str] = {
    "school": "Student's school ('GP' = Gabriel Pereira, 'MS' = Mousinho da Silveira)",
    "sex": "Student's sex ('F' = Female, 'M' = Male)",
    "age": "Student's age (15 to 22)",
    "address": "Home address type ('U' = Urban, 'R' = Rural)",
    "famsize": "Family size ('LE3' = <= 3, 'GT3' = > 3)",
    "Pstatus": "Parent cohabitation status ('T' = Together, 'A' = Apart)",
    "Medu": "Mother's education (0=none, 1=4th, 2=5th-9th, 3=secondary, 4=higher)",
    "Fedu": "Father's education (0=none, 1=4th, 2=5th-9th, 3=secondary, 4=higher)",
    "Mjob": "Mother's job category",
    "Fjob": "Father's job category",
    "reason": "Reason to choose school",
    "guardian": "Student's guardian",
    "traveltime": "Home to school travel time (1=<15m, 2=15-30m, 3=30m-1h, 4=>1h)",
    "studytime": "Weekly study time (1=<2h, 2=2-5h, 3=5-10h, 4=>10h)",
    "failures": "Number of past class failures (0 to 3; 4 represents >=4)",
    "schoolsup": "Extra educational school support (yes/no)",
    "famsup": "Family educational support (yes/no)",
    "paid": "Extra paid classes within Mathematics (yes/no)",
    "activities": "Extra-curricular activities (yes/no)",
    "nursery": "Attended nursery school (yes/no)",
    "higher": "Wants to take higher education (yes/no)",
    "internet": "Internet access at home (yes/no)",
    "romantic": "In a romantic relationship (yes/no)",
    "famrel": "Quality of family relationships (1=very bad to 5=excellent)",
    "freetime": "Free time after school (1=very low to 5=very high)",
    "goout": "Going out with friends (1=very low to 5=very high)",
    "Dalc": "Workday alcohol consumption (1=very low to 5=very high)",
    "Walc": "Weekend alcohol consumption (1=very low to 5=very high)",
    "health": "Current health status (1=very bad to 5=very good)",
    "absences": "Number of school absences (0 to 93)",
    "G1": "First period Mathematics grade (0 to 20)",
    "G2": "Second period Mathematics grade (0 to 20)",
    "G3": "Final Mathematics grade (0 to 20 — Target Variable)",
}


@st.cache_data
def get_cached_data() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    raw = load_dataset(RAW_DATA_PATH, auto_download=False)
    cleaned = clean_dataset(raw)
    inspection = inspect_dataset(raw)
    return raw, cleaned, inspection


@st.cache_resource
def ensure_models_compatible() -> None:
    """Ensure saved models exist and match the runtime scikit-learn/Python version."""
    summary_path = MODELS_DIR / "training_summary.json"
    linear_path = MODELS_DIR / "linear_model.pkl"
    needs_train = not (summary_path.exists() and linear_path.exists())

    if not needs_train:
        try:
            bundle = joblib.load(linear_path)
            if bundle.get("sklearn_version"):
                import sklearn
                if bundle["sklearn_version"] != sklearn.__version__:
                    needs_train = True
        except Exception:
            needs_train = True

    if needs_train:
        from Source_Code.train_model import train_all_models
        train_all_models()


@st.cache_data
def get_training_summary() -> dict[str, Any]:
    ensure_models_compatible()
    summary_path = MODELS_DIR / "training_summary.json"
    with summary_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def apply_theme_css(dark_mode: bool) -> str:
    """Inject clean Light or Dark academic dashboard CSS and return Plotly template."""
    if dark_mode:
        st.markdown(
            """
            <style>
            .stApp, [data-testid="stHeader"] { background-color: #0f172a; color: #e2e8f0; }
            section[data-testid="stSidebar"] { background-color: #0f172a; border-right: 1px solid #1e293b; color: #e2e8f0; }
            section[data-testid="stSidebar"] * { color: #e2e8f0 !important; }
            section[data-testid="stSidebar"] div[data-testid="stButton"] button {
                width: 100% !important;
                display: flex !important;
                justify-content: flex-start !important;
                align-items: center !important;
                text-align: left !important;
                border-radius: 8px !important;
                padding: 0.5rem 0.85rem !important;
                background-color: #1e293b !important;
                border: 1px solid #334155 !important;
                border-left: 4px solid transparent !important;
            }
            section[data-testid="stSidebar"] div[data-testid="stButton"] button div,
            section[data-testid="stSidebar"] div[data-testid="stButton"] button p {
                width: 100% !important;
                text-align: left !important;
                margin: 0 !important;
            }
            section[data-testid="stSidebar"] button[kind="secondary"]:hover {
                background-color: #273549 !important;
            }
            section[data-testid="stSidebar"] button[kind="primary"] {
                background-color: #334155 !important;
                border: 1px solid #475569 !important;
                border-left: 4px solid #38bdf8 !important;
                font-weight: 600 !important;
            }
            .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp p, .stApp li,
            [data-testid="stMetricValue"], [data-testid="stMetricLabel"] { color: #e2e8f0 !important; }
            .stApp code { background-color: #1e293b !important; color: #7dd3fc !important; }
            .metric-card {
                background: #1e293b; border: 1px solid #334155; border-radius: 10px;
                padding: 1rem 1.2rem; margin-bottom: 0.75rem;
            }
            .equation-box {
                background: #1e293b; border-left: 4px solid #38bdf8; padding: 1rem;
                border-radius: 6px; font-family: monospace; color: #f8fafc;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )
        return "plotly_dark"

    st.markdown(
        """
        <style>
        .stApp, [data-testid="stHeader"] { background-color: #f8fafc; color: #0f172a; }
        section[data-testid="stSidebar"] { background-color: #f8fafc; border-right: 1px solid #e2e8f0; color: #0f172a; }
        section[data-testid="stSidebar"] * { color: #0f172a !important; }
        section[data-testid="stSidebar"] div[data-testid="stButton"] button {
            width: 100% !important;
            display: flex !important;
            justify-content: flex-start !important;
            align-items: center !important;
            text-align: left !important;
            border-radius: 8px !important;
            padding: 0.5rem 0.85rem !important;
            background-color: #f1f5f9 !important;
            border: 1px solid #e2e8f0 !important;
            border-left: 4px solid transparent !important;
        }
        section[data-testid="stSidebar"] div[data-testid="stButton"] button div,
        section[data-testid="stSidebar"] div[data-testid="stButton"] button p {
            width: 100% !important;
            text-align: left !important;
            margin: 0 !important;
        }
        section[data-testid="stSidebar"] button[kind="secondary"]:hover {
            background-color: #e2e8f0 !important;
        }
        section[data-testid="stSidebar"] button[kind="primary"] {
            background-color: #e2e8f0 !important;
            border: 1px solid #cbd5e1 !important;
            border-left: 4px solid #2563eb !important;
            font-weight: 600 !important;
        }
        section[data-testid="stSidebar"] button[kind="primary"] * {
            color: #1e3a8a !important;
        }
        [data-testid="stMetricValue"], [data-testid="stMetricLabel"] { color: #0f172a !important; }
        .stApp code { background-color: #e2e8f0 !important; color: #0f172a !important; }
        .metric-card {
            background: #ffffff; border: 1px solid #e2e8f0; border-radius: 10px;
            padding: 1rem 1.2rem; margin-bottom: 0.75rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.05);
        }
        .equation-box {
            background: #eff6ff; border-left: 4px solid #2563eb; padding: 1rem;
            border-radius: 6px; font-family: monospace; color: #1e3a8a;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )
    return "plotly_white"


def render_home(df: pd.DataFrame, summary: dict[str, Any]) -> None:
    st.title("STUDENT PERFORMANCE ANALYTICS")
    st.subheader("Student Academic Performance Prediction Using Mathematical Modelling")
    st.markdown(
        "Predicting student final examination marks (`G3`, 0–20 scale) using **Multiple Linear Regression**, "
        "**Polynomial Regression**, **Least Squares Estimation**, and **Pearson Correlation Analysis** "
        "on the official UCI Student Performance Mathematics dataset (`student-mat.csv`)."
    )

    comp_df = pd.DataFrame(summary["comparison"])
    best_b = comp_df[comp_df["Experiment"].str.contains("Experiment B")].sort_values("R2", ascending=False).iloc[0]
    best_a = comp_df[comp_df["Experiment"].str.contains("Experiment A")].sort_values("R2", ascending=False).iloc[0]

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Dataset Records", f"{df.shape[0]} students")
    col2.metric("Total Attributes", f"{df.shape[1]} variables")
    col3.metric("Best Exp B R² (With G1/G2)", f"{best_b['R2']:.4f}")
    col4.metric("Best Exp A R² (No G1/G2)", f"{best_a['R2']:.4f}")

    st.divider()
    left, right = st.columns([1.2, 1])
    with left:
        st.markdown("### Selected Mathematical Models")
        st.markdown(
            """
            1. **Multiple Linear Regression (Least Squares OLS)**:
               Models final marks $Y = a + b_1 X_1 + b_2 X_2 + \\dots + b_p X_p$ by minimizing the Sum of Squared Errors (SSE).
            2. **Polynomial Regression (Degree 2)**:
               Tests quadratic curvature $Y = b_0 + b_1 X + b_2 X^2$ and interaction terms to evaluate nonlinear relationships.
            3. **Correlation Analysis (Pearson $r$)**:
               Measures linear strength and direction between study time, previous grades, absences, past failures, and final grade `G3`.
            """
        )
        st.info(
            "**Important Data Transparency Note:** The UCI `student-mat.csv` dataset includes `studytime`, "
            "`failures`, `absences` (attendance proxy), `G1`, `G2`, and `G3`. Direct *attendance percentage* and "
            "*assignment completion* columns do not exist in the UCI dataset and are therefore not fabricated."
        )

    with right:
        st.markdown("### Main Project Objectives")
        st.markdown(
            """
            - Quantify how study habits, absences, past failures, and prior grades relate to final exam marks.
            - Derive regression parameters using the Least Squares method ($SSE$ minimization & normal equation).
            - Compare **Experiment A** (behavioral/demographic factors without `G1`/`G2`) vs **Experiment B** (including `G1` & `G2`) on an identical 80:20 split.
            - Provide an interactive, validated prediction tool powered strictly by trained Scikit-learn pipelines.
            """
        )


def render_dataset_explorer(raw_df: pd.DataFrame, cleaned_df: pd.DataFrame, inspection: dict[str, Any]) -> None:
    st.title("Dataset Explorer")
    st.caption("Explore `Dataset/student-mat.csv` (395 records, 33 UCI attributes), inspect data quality, and filter records.")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", inspection["rows"])
    c2.metric("Columns", inspection["columns"])
    c3.metric("Missing Values", inspection["total_missing"])
    c4.metric("Duplicate Rows", inspection["duplicate_rows"])

    st.markdown("### Search and Filter Records")
    f1, f2, f3, f4 = st.columns(4)
    school_filter = f1.multiselect("School", options=sorted(cleaned_df["school"].unique()), default=sorted(cleaned_df["school"].unique()))
    sex_filter = f2.multiselect("Sex", options=sorted(cleaned_df["sex"].unique()), default=sorted(cleaned_df["sex"].unique()))
    study_filter = f3.multiselect("Study Time (1-4)", options=[1, 2, 3, 4], default=[1, 2, 3, 4])
    g3_range = f4.slider("Final Grade G3 Range", min_value=0, max_value=20, value=(0, 20))

    search_text = st.text_input("Search across text columns (e.g., 'teacher', 'course', 'yes')", value="").strip().lower()

    filtered = cleaned_df[
        cleaned_df["school"].isin(school_filter)
        & cleaned_df["sex"].isin(sex_filter)
        & cleaned_df["studytime"].isin(study_filter)
        & cleaned_df["G3"].between(g3_range[0], g3_range[1])
    ]
    if search_text:
        mask = filtered.astype(str).apply(lambda col: col.str.lower().str.contains(search_text, na=False)).any(axis=1)
        filtered = filtered[mask]

    st.write(f"Showing **{len(filtered)}** of **{len(cleaned_df)}** student records.")
    st.dataframe(filtered, use_container_width=True, height=320)

    if PROCESSED_DATA_PATH.exists():
        csv_bytes = PROCESSED_DATA_PATH.read_bytes()
        st.download_button(
            label="Download Processed Dataset (processed_data.csv)",
            data=csv_bytes,
            file_name="processed_data.csv",
            mime="text/csv",
        )

    tab1, tab2, tab3 = st.tabs(["Column Information", "Missing & Validity Check", "Statistical Summary"])
    with tab1:
        col_info = pd.DataFrame(
            {
                "Column": raw_df.columns,
                "Data Type": [str(raw_df[c].dtype) for c in raw_df.columns],
                "Unique Values": [int(raw_df[c].nunique()) for c in raw_df.columns],
                "Description": [ATTRIBUTE_DESCRIPTIONS.get(c, "") for c in raw_df.columns],
            }
        )
        st.dataframe(col_info, use_container_width=True, height=360)

    with tab2:
        miss_df = pd.DataFrame(
            {
                "Column": list(inspection["missing_by_column"].keys()),
                "Missing Count": list(inspection["missing_by_column"].values()),
            }
        )
        st.dataframe(miss_df, use_container_width=True, height=300)
        if not inspection["invalid_value_counts"]:
            st.success("All 395 records passed domain bound and category validation checks with zero invalid entries.")
        else:
            st.warning(f"Invalid entries detected: {inspection['invalid_value_counts']}")

    with tab3:
        st.dataframe(cleaned_df.describe().T.round(3), use_container_width=True)


def render_mathematical_modelling(df: pd.DataFrame, summary: dict[str, Any], template: str) -> None:
    st.title("Mathematical Modelling")
    st.markdown(
        "Step-by-step mathematical formulation of **Multiple Linear Regression**, "
        "**Least Squares Estimation**, **Pearson Correlation Analysis**, and **Polynomial Regression**."
    )

    tab_b, tab_a = st.tabs(["Experiment B (Core 5 + G1/G2)", "Experiment A (Core 5 Behavioral Only)"])
    for tab, eq_key in [(tab_b, "experiment_b_core"), (tab_a, "experiment_a_core")]:
        with tab:
            eq_data = summary["ols_equations"][eq_key]

            st.markdown("### 1. Multiple Linear Regression Equation")
            st.latex(r"Y = a + b_1 X_1 + b_2 X_2 + b_3 X_3 + b_4 X_4 + b_5 X_5")
            st.markdown(f'<div class="equation-box">{eq_data["equation"]}</div>', unsafe_allow_html=True)

            coef_rows = [{"Term": "Intercept (a)", "Feature": "Constant baseline", "Coefficient": eq_data["intercept"]}]
            for idx, (feat, val) in enumerate(eq_data["coefficients"].items(), start=1):
                coef_rows.append(
                    {
                        "Term": f"b{idx} ({feat})",
                        "Feature": ATTRIBUTE_DESCRIPTIONS.get(feat, feat),
                        "Coefficient": val,
                    }
                )
            st.dataframe(pd.DataFrame(coef_rows), use_container_width=True)

            st.markdown("### 2. Least Squares Method Derivation & Diagnostics")
            c1, c2 = st.columns(2)
            with c1:
                st.latex(r"SSE = \sum_{i=1}^{n} (Y_i - \hat{Y}_i)^2")
                st.latex(r"\hat{\beta} = (X^T X)^{-1} X^T Y")
                st.markdown(
                    "In implementation, we solve $\\min_{\\beta} \\|Y - X\\beta\\|_2^2$ via **QR/SVD decomposition** "
                    "(`numpy.linalg.lstsq`) instead of direct matrix inversion, ensuring numerical stability when predictors "
                    "are correlated (for example, `G1` and `G2`)."
                )
            with c2:
                st.metric("Training SSE (Minimized)", f"{eq_data['sse_train']:.2f}")
                st.metric("Residual Standard Error (s_e)", f"{eq_data['residual_std_error']:.4f}")
                st.metric("Design Matrix Condition Number", f"{eq_data['condition_number']:.2f}")
                if eq_data["normal_eq_max_diff"] is not None:
                    st.caption(
                        f"Max coefficient difference vs direct Normal Equation: `{eq_data['normal_eq_max_diff']:.2e}` "
                        "(confirms numerical equivalence on this well-conditioned subset)."
                    )

    st.divider()
    st.markdown("### 3. Pearson Correlation Analysis")
    st.latex(r"r = \frac{\sum (X_i - \bar{X})(Y_i - \bar{Y})}{\sqrt{\sum (X_i - \bar{X})^2 \sum (Y_i - \bar{Y})^2}}")
    corr_res = compute_correlation_analysis(df)
    st.dataframe(corr_res["summary"], use_container_width=True)

    st.divider()
    st.markdown("### 4. Polynomial Regression (Quadratic Nonlinear Check)")
    st.latex(r"Y = b_0 + b_1 X + b_2 X^2")
    poly_var = st.selectbox("Inspect Univariate Quadratic Fit for:", options=["G2", "studytime"])
    poly_info = summary["univariate_polynomials"][poly_var]
    lin_info = fit_univariate_polynomial(df[poly_var], df["G3"], degree=1, feature_name=poly_var)

    st.markdown(f'<div class="equation-box">Quadratic: {poly_info["equation"]}</div>', unsafe_allow_html=True)
    st.caption(f"Linear baseline: `{lin_info['equation']}`")

    x_vals = df[poly_var].to_numpy(dtype=float)
    y_vals = df["G3"].to_numpy(dtype=float)
    x_grid = np.linspace(x_vals.min(), x_vals.max(), 120)
    b0_l, b1_l = lin_info["coefficients"]
    b0_p, b1_p, b2_p = poly_info["coefficients"]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=x_vals, y=y_vals, mode="markers", name="Observed Students", opacity=0.55))
    fig.add_trace(go.Scatter(x=x_grid, y=b0_l + b1_l * x_grid, mode="lines", name="Linear (Degree 1)", line=dict(width=3)))
    fig.add_trace(
        go.Scatter(
            x=x_grid,
            y=b0_p + b1_p * x_grid + b2_p * (x_grid ** 2),
            mode="lines",
            name="Quadratic (Degree 2)",
            line=dict(width=3, dash="dash"),
        )
    )
    fig.update_layout(
        title=f"Linear vs Quadratic Fit: {poly_var} vs Final Grade (G3)",
        xaxis_title=poly_var,
        yaxis_title="Final Grade G3 (0-20)",
        template=template,
    )
    st.plotly_chart(fig, use_container_width=True)


def render_performance_analysis(df: pd.DataFrame, summary: dict[str, Any], template: str) -> None:
    st.title("Performance Analysis")
    st.markdown("Visual exploration of academic habits, previous grades, absences, correlations, and model comparisons.")

    row1_l, row1_r = st.columns(2)
    with row1_l:
        study_labels = {1: "1 (<2h)", 2: "2 (2-5h)", 3: "3 (5-10h)", 4: "4 (>10h)"}
        plot_df = df.copy()
        plot_df["Study Time"] = plot_df["studytime"].map(study_labels)
        fig1 = px.box(
            plot_df,
            x="Study Time",
            y="G3",
            category_orders={"Study Time": [study_labels[i] for i in [1, 2, 3, 4]]},
            color="Study Time",
            title="Study Habits: Weekly Study Time vs Final Grade (G3)",
            template=template,
        )
        fig1.update_layout(showlegend=False, yaxis_title="Final Grade G3 (0-20)")
        st.plotly_chart(fig1, use_container_width=True)

    with row1_r:
        fig2 = px.scatter(
            df,
            x="G2",
            y="G3",
            color="failures",
            hover_data=["G1", "studytime", "absences"],
            title="Previous Grade (G2) vs Final Grade (G3) Colored by Past Failures",
            template=template,
        )
        fig2.update_layout(xaxis_title="Second Period Grade G2 (0-20)", yaxis_title="Final Grade G3 (0-20)")
        st.plotly_chart(fig2, use_container_width=True)

    row2_l, row2_r = st.columns(2)
    with row2_l:
        fig3 = px.scatter(
            df,
            x="absences",
            y="G3",
            color="studytime",
            title="School Absences (Attendance Proxy) vs Final Grade (G3)",
            template=template,
        )
        fig3.update_layout(xaxis_title="School Absences", yaxis_title="Final Grade G3 (0-20)")
        st.plotly_chart(fig3, use_container_width=True)

    with row2_r:
        melted = df[["G1", "G2", "G3"]].melt(var_name="Period", value_name="Grade")
        fig4 = px.histogram(
            melted,
            x="Grade",
            color="Period",
            barmode="group",
            nbins=21,
            title="Academic Performance Distribution (G1, G2, G3)",
            template=template,
        )
        fig4.update_layout(xaxis_title="Grade (0-20)", yaxis_title="Student Count")
        st.plotly_chart(fig4, use_container_width=True)

    st.markdown("### Pearson Correlation Heatmap")
    corr_mat = compute_correlation_analysis(df)["matrix"]
    fig_heat = px.imshow(
        corr_mat.round(2),
        text_auto=True,
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title="Correlation Heatmap of Numeric Student Attributes",
        template=template,
    )
    fig_heat.update_layout(height=540)
    st.plotly_chart(fig_heat, use_container_width=True)

    st.markdown("### Model Comparison Across Experiments")
    comp_df = pd.DataFrame(summary["comparison"])
    fig_comp = px.bar(
        comp_df,
        x="R2",
        y="Model",
        color="Experiment",
        orientation="h",
        barmode="group",
        title="Test R² Score Comparison (80:20 Split)",
        template=template,
    )
    fig_comp.update_layout(xaxis_title="Test R² (Higher is Better)", yaxis_title="")
    st.plotly_chart(fig_comp, use_container_width=True)


def render_student_prediction(df: pd.DataFrame, template: str) -> None:
    st.title("Student Prediction")
    st.markdown(
        "Enter student parameters below to compute a real prediction using the trained mathematical models. "
        "Choose **Experiment B** when prior period grades (`G1`, `G2`) are available, or **Experiment A** "
        "to predict solely from study habits and background factors."
    )

    model_options = {
        "Experiment B — Multiple Linear Regression (Core 5 + G1/G2)": "linear_exp_b_core",
        "Experiment B — Polynomial Regression (Degree 2, Core 5 + G1/G2)": "polynomial_exp_b",
        "Experiment B — Multiple Linear Regression (Full 32 Features + G1/G2)": "linear_exp_b_full",
        "Experiment A — Multiple Linear Regression (Core 5 Behavioral Only)": "linear_exp_a_core",
        "Experiment A — Multiple Linear Regression (Full 30 Behavioral Features)": "linear_exp_a_full",
        "Experiment A — Polynomial Regression (Degree 2, Core 5 Behavioral)": "polynomial_exp_a",
    }

    selected_label = st.selectbox("Select Trained Model:", options=list(model_options.keys()))
    model_key = model_options[selected_label]
    bundle = load_model_bundle(model_key)
    uses_grades = "G1" in bundle["feature_columns"]
    is_full = len(bundle["feature_columns"]) > 10

    with st.form("prediction_form"):
        st.markdown("#### Academic & Behavioral Inputs")
        c1, c2, c3 = st.columns(3)
        studytime = c1.selectbox(
            "Weekly Study Time (1–4)",
            options=[1, 2, 3, 4],
            index=1,
            format_func=lambda x: {1: "1 (<2 hrs)", 2: "2 (2–5 hrs)", 3: "3 (5–10 hrs)", 4: "4 (>10 hrs)"}[x],
        )
        failures = c2.number_input("Past Class Failures (0–4)", min_value=0, max_value=4, value=0, step=1)
        absences = c3.number_input("School Absences (0–93)", min_value=0, max_value=93, value=4, step=1)

        user_inputs: dict[str, Any] = {
            "studytime": int(studytime),
            "failures": int(failures),
            "absences": int(absences),
        }

        if uses_grades:
            g1_col, g2_col = st.columns(2)
            g1 = g1_col.slider("First Period Grade G1 (0–20)", min_value=0, max_value=20, value=12)
            g2 = g2_col.slider("Second Period Grade G2 (0–20)", min_value=0, max_value=20, value=12)
            user_inputs["G1"] = int(g1)
            user_inputs["G2"] = int(g2)
        else:
            gh1, gh2 = st.columns(2)
            goout = gh1.slider("Going Out with Friends (1=Very Low to 5=Very High)", min_value=1, max_value=5, value=3)
            health = gh2.slider("Health Status (1=Very Bad to 5=Very Good)", min_value=1, max_value=5, value=4)
            user_inputs["goout"] = int(goout)
            user_inputs["health"] = int(health)

        if is_full:
            with st.expander("Additional Behavioral & Demographic Inputs (Full Model)", expanded=True):
                a1, a2, a3, a4 = st.columns(4)
                user_inputs["age"] = a1.number_input("Age (15–22)", min_value=15, max_value=22, value=17)
                user_inputs["Medu"] = a2.selectbox("Mother's Education (0–4)", [0, 1, 2, 3, 4], index=3)
                user_inputs["Fedu"] = a3.selectbox("Father's Education (0–4)", [0, 1, 2, 3, 4], index=2)
                user_inputs["goout"] = a4.slider("Go Out (1–5)", 1, 5, int(user_inputs.get("goout", 3)))

                b1, b2, b3, b4 = st.columns(4)
                user_inputs["health"] = b1.slider("Health (1–5)", 1, 5, int(user_inputs.get("health", 4)))
                user_inputs["higher"] = b2.selectbox("Higher Education Goal", ["yes", "no"], index=0)
                user_inputs["schoolsup"] = b3.selectbox("School Support", ["no", "yes"], index=0)
                user_inputs["famsup"] = b4.selectbox("Family Support", ["yes", "no"], index=0)

                c_1, c_2, c_3 = st.columns(3)
                user_inputs["internet"] = c_1.selectbox("Home Internet", ["yes", "no"], index=0)
                user_inputs["activities"] = c_2.selectbox("Extracurricular Activities", ["yes", "no"], index=0)
                user_inputs["sex"] = c_3.selectbox("Sex", ["F", "M"], index=0)

        submitted = st.form_submit_button("Predict Final Grade", type="primary")

    if submitted:
        try:
            result = predict_student_grade(
                user_inputs=user_inputs,
                model_key_or_path=model_key,
                allow_optional_defaults=is_full,
            )
        except ValueError as err:
            st.error(f"Input Validation Error: {err}")
            return
        except Exception as err:
            st.error(f"Prediction Error: {err}")
            return

        st.success("Prediction generated from the trained regression pipeline.")
        m1, m2, m3 = st.columns(3)
        m1.metric("Predicted Final Grade (G3)", f"{result['predicted_grade']:.2f} / 20")
        low_ci, high_ci = result["confidence_interval_95"]
        m2.metric("95% Prediction Interval", f"{low_ci:.2f} – {high_ci:.2f}")
        m3.metric("Model Test R² / RMSE", f"R²={result['model_metrics']['R2']:.3f} | RMSE={result['model_metrics']['RMSE']:.2f}")

        st.caption(f"**Selected Model:** {result['model_name']} ({result['experiment']}). {result['uncertainty_note']}")
        if result["was_clipped"]:
            st.info(
                f"Unclipped linear output was {result['raw_prediction']:.2f}; bounded to valid UCI G3 range [0, 20]."
            )

        left, right = st.columns(2)
        with left:
            st.markdown("#### Input Summary")
            summary_items = [{"Feature": k, "Value": v} for k, v in user_inputs.items()]
            st.dataframe(pd.DataFrame(summary_items), use_container_width=True, height=260)

        with right:
            st.markdown("#### Prediction vs Cohort Distribution")
            fig_dist = px.histogram(
                df,
                x="G3",
                nbins=21,
                title="Where This Prediction Sits in the UCI Math Cohort",
                template=template,
            )
            fig_dist.add_vline(
                x=result["predicted_grade"],
                line_width=3,
                line_dash="dash",
                line_color="#dc2626",
                annotation_text=f"Predicted: {result['predicted_grade']:.2f}",
                annotation_position="top right",
            )
            fig_dist.update_layout(xaxis_title="Final Grade G3 (0-20)", yaxis_title="Student Count")
            st.plotly_chart(fig_dist, use_container_width=True)

        # Feature contribution explanation for linear models
        pipeline = bundle["pipeline"]
        if "poly" not in pipeline.named_steps:
            st.markdown("#### Prediction Explanation (Feature Contributions)")
            prep = pipeline.named_steps["prep"]
            reg = pipeline.named_steps["reg"]
            input_row = pd.DataFrame([result["validated_inputs"]], columns=bundle["feature_columns"])
            transformed = prep.transform(input_row)[0]
            feat_names = list(prep.get_feature_names_out())
            contributions = transformed * reg.coef_
            contrib_df = pd.DataFrame(
                {
                    "Transformed Feature": [n.replace("num__", "").replace("cat__", "") for n in feat_names],
                    "Contribution to G3 (vs Mean)": np.round(contributions, 4),
                }
            ).sort_values("Contribution to G3 (vs Mean)", key=lambda s: s.abs(), ascending=False).head(10)

            fig_c = px.bar(
                contrib_df,
                x="Contribution to G3 (vs Mean)",
                y="Transformed Feature",
                orientation="h",
                title="Top Feature Contributions Relative to Training Average",
                template=template,
            )
            st.plotly_chart(fig_c, use_container_width=True)


def render_model_evaluation(summary: dict[str, Any], template: str) -> None:
    st.title("Model Evaluation")
    st.markdown(
        "All models were evaluated on the exact same **80:20 train-test split** "
        f"(`train = {summary['train_records']}`, `test = {summary['test_records']}`, `random_state = {summary['random_seed']}`)."
    )

    comp_df = pd.DataFrame(summary["comparison"])
    st.dataframe(comp_df, use_container_width=True)

    st.info(
        "**Why Experiment B outperforms Experiment A:** `G1` and `G2` represent earlier examination grades in the exact "
        "same Mathematics course on the same 0–20 scale ($r \\approx 0.90$ with `G3`). Behavioral attributes alone "
        "(Experiment A) explain roughly 14% of unseen test variance (`R² = 0.1415`), whereas adding `G1` and `G2` raises "
        "test `R²` to `0.78–0.79` and cuts `RMSE` roughly in half (`4.20` down to `2.05–2.11`)."
    )

    eval_choices = {
        "Experiment B — Multiple Linear Regression (Core 5 + G1/G2)": "exp_b_core_linear",
        "Experiment B — Simple Linear Regression (G2)": "exp_b_simple",
        "Experiment B — Polynomial Regression (Degree 2, Core 5 + G1/G2)": "exp_b_poly",
        "Experiment B — Multiple Linear Regression (Full + G1/G2)": "exp_b_linear",
        "Experiment A — Multiple Linear Regression (Full Behavioral)": "exp_a_linear",
        "Experiment A — Multiple Linear Regression (Core 5)": "exp_a_core_linear",
        "Experiment A — Simple Linear Regression (failures)": "exp_a_simple",
        "Experiment A — Polynomial Regression (Degree 2, Core 5)": "exp_a_poly",
    }
    chosen_label = st.selectbox("Inspect Actual vs Predicted & Residuals For:", options=list(eval_choices.keys()))
    chosen_key = eval_choices[chosen_label]

    y_true = np.array(summary["test_actual"], dtype=float)
    y_pred = np.array(summary["test_predictions"][chosen_key], dtype=float)
    residuals = y_true - y_pred

    c1, c2 = st.columns(2)
    with c1:
        fig_avp = go.Figure()
        fig_avp.add_trace(go.Scatter(x=y_true, y=y_pred, mode="markers", name="Test Students", marker=dict(size=8, opacity=0.7)))
        fig_avp.add_trace(go.Scatter(x=[0, 20], y=[0, 20], mode="lines", name="Ideal (Actual = Predicted)", line=dict(color="red", dash="dash")))
        fig_avp.update_layout(
            title="Actual vs Predicted Final Grades",
            xaxis_title="Actual G3 (0-20)",
            yaxis_title="Predicted G3",
            template=template,
        )
        st.plotly_chart(fig_avp, use_container_width=True)

    with c2:
        fig_res = px.histogram(
            x=residuals,
            nbins=18,
            title="Residual Distribution (Actual - Predicted)",
            template=template,
        )
        fig_res.add_vline(x=0, line_dash="dash", line_color="red")
        fig_res.update_layout(xaxis_title="Residual Error", yaxis_title="Count")
        st.plotly_chart(fig_res, use_container_width=True)

    fig_rvp = px.scatter(
        x=y_pred,
        y=residuals,
        title="Residuals vs Predicted Values",
        template=template,
    )
    fig_rvp.add_hline(y=0, line_dash="dash", line_color="red")
    fig_rvp.update_layout(xaxis_title="Predicted G3", yaxis_title="Residual (Actual - Predicted)")
    st.plotly_chart(fig_rvp, use_container_width=True)


def render_about_project() -> None:
    st.title("About Project")
    st.markdown(
        """
        ### Problem Statement
        Educational institutions need transparent, interpretable mathematical tools to understand which academic and
        behavioral factors influence final examination outcomes and to identify students who may benefit from timely support.

        ### Objectives
        - Analyze the official UCI Student Performance Mathematics dataset (`student-mat.csv`, 395 students, 33 attributes).
        - Formulate and solve Multiple Linear Regression and Degree-2 Polynomial Regression models via Ordinary Least Squares.
        - Conduct Pearson correlation analysis across study time, prior grades (`G1`, `G2`), absences, and past failures.
        - Compare behavioral-only models (**Experiment A**) against models incorporating previous grades (**Experiment B**).

        ### Methodology & Mathematical Concepts
        - **Preprocessing Pipeline**: Median/mode imputation, one-hot encoding, and standard scaling inside Scikit-learn `Pipeline` on an 80:20 split (`random_state=42`) to prevent data leakage.
        - **Least Squares Estimation**: Minimizing $SSE = \\sum(Y_i - \\hat{Y}_i)^2$ via QR/SVD (`np.linalg.lstsq`) and verifying against the Normal Equation $\\beta = (X^T X)^{-1} X^T Y$.
        - **Evaluation Metrics**: MAE, MSE, RMSE, and $R^2$ computed from first principles.

        ### Technology Stack
        Python 3, NumPy, SciPy, Pandas, Scikit-learn, Matplotlib, Seaborn, Plotly, Streamlit, Jupyter Notebook, Pytest.

        ### Limitations
        - **Missing Variables**: Direct *attendance percentage* and *assignment completion* are absent from UCI `student-mat.csv`; `absences` serves as an attendance proxy and assignment completion is excluded rather than fabricated.
        - **Sample Size & Zero-Grade Cluster**: With 395 students and several zero final grades (`G3 = 0` despite non-zero `G1`), linear models have inherent residual variance.
        - **Scope**: Trained on Portuguese secondary-school Mathematics data; coefficients should be re-calibrated before applying to other institutions.

        ### Future Scope
        - Incorporate real attendance percentage and assignment submission logs from an institutional LMS.
        - Evaluate regularized linear models (Ridge/Lasso) and cross-validation for high-dimensional feature sets.
        - Extend to `student-por.csv` and multi-semester longitudinal tracking.
        """
    )


def main() -> None:
    raw_df, cleaned_df, inspection = get_cached_data()
    summary = get_training_summary()

    pages = [
        ("Home", "🏠"),
        ("Dataset Explorer", "🗂️"),
        ("Mathematical Modelling", "📐"),
        ("Performance Analysis", "📈"),
        ("Student Prediction", "🎯"),
        ("Model Evaluation", "🧪"),
        ("About Project", "📘"),
    ]
    if "active_page" not in st.session_state:
        st.session_state.active_page = "Home"

    with st.sidebar:
        st.markdown("## 📊 STUDENT PERFORMANCE ANALYTICS")
        st.caption("BTech 2nd-Year Mathematical Modelling Project")
        dark_mode = st.toggle("Dark Theme", value=False)
        template = apply_theme_css(dark_mode)

        st.markdown("**Navigation**")
        for page_name, icon in pages:
            is_active = st.session_state.active_page == page_name
            if st.button(
                f"{icon}  {page_name}",
                key=f"nav_{page_name}",
                use_container_width=True,
                type="primary" if is_active else "secondary",
            ):
                st.session_state.active_page = page_name
                st.rerun()

        st.divider()
        st.caption("Dataset: UCI Student Performance (Math)")
        st.caption(f"Records: {len(cleaned_df)} | Split: 80/20 (seed=42)")

    page = st.session_state.active_page

    if page == "Home":
        render_home(cleaned_df, summary)
    elif page == "Dataset Explorer":
        render_dataset_explorer(raw_df, cleaned_df, inspection)
    elif page == "Mathematical Modelling":
        render_mathematical_modelling(cleaned_df, summary, template)
    elif page == "Performance Analysis":
        render_performance_analysis(cleaned_df, summary, template)
    elif page == "Student Prediction":
        render_student_prediction(cleaned_df, template)
    elif page == "Model Evaluation":
        render_model_evaluation(summary, template)
    elif page == "About Project":
        render_about_project()


if __name__ == "__main__":
    main()
