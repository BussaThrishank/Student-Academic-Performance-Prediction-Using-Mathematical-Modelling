# Student Academic Performance Prediction Using Mathematical Modelling

**BTech 2nd Year Computer Science & Engineering — Academic Project Report**

---

## 1. Abstract

Predicting student academic performance early in an academic term enables educators to deliver timely academic guidance. This project implements a mathematical modelling and predictive analytics system for forecasting final secondary-school Mathematics examination grades (`G3`, scored 0–20) using the official UCI Student Performance dataset (`student-mat.csv`, 395 records, 33 attributes). Four mathematical methods are formulated and evaluated: **Multiple Linear Regression**, **Polynomial Regression (Degree 2)**, **Pearson Correlation Analysis**, and the **Least Squares Method** via numerically stable QR/SVD decomposition (`np.linalg.lstsq`). To ensure rigorous evaluation without data leakage, all preprocessing steps (imputation, one-hot encoding, and standard scaling) are encapsulated within Scikit-learn `Pipeline` objects fitted strictly on an 80:20 training-testing split (`n_train = 316`, `n_test = 79`, `random_state = 42`). Furthermore, two structured experiments are compared: **Experiment A** (predicting `G3` using behavioral and demographic attributes without `G1` or `G2`) and **Experiment B** (incorporating previous period grades `G1` and `G2`). Experimental findings confirm that behavioral variables alone yield modest predictive power (`Best Test R² = 0.1415`, `RMSE = 4.1957`), whereas incorporating `G1` and `G2` significantly elevates test accuracy (`Simple Linear G2 R² = 0.7944`, `RMSE = 2.0533`; `Multiple Linear Core 5 + G1/G2 R² = 0.7822`, `RMSE = 2.1134`). The complete system is deployed as an interactive 7-page Streamlit dashboard (`STUDENT PERFORMANCE ANALYTICS`) and verified by a 10-case Pytest suite.

---

## 2. Introduction

Educational institutions generate substantial student data covering attendance, study schedules, prior test marks, and demographic context. However, raw academic records rarely provide actionable insights unless analyzed through quantitative frameworks. Mathematical modelling translates these relationships into explicit equations—such as $Y = a + b_1 X_1 + b_2 X_2 + \dots + b_p X_p$—where every coefficient quantifies the marginal impact of an academic factor on final examination outcomes.

For a 2nd-year BTech Computer Science and Engineering student, this project bridges core engineering mathematics (Linear Algebra, Calculus-based error minimization, and Probability/Statistics) with modern Python data science tooling (NumPy, SciPy, Pandas, Scikit-learn, Plotly, and Streamlit).

---

## 3. Problem Statement

Academic mentors often recognize struggling students only after final grades are published, when intervention is too late. At the same time, black-box machine learning models do not easily explain *how* study time, absences, past failures, or intermediate exam marks influence final scores. There is a need for an interpretable, mathematically grounded, and leakage-free predictive system that:
1. Estimates final examination grades on a validated 0–20 scale.
2. Separates the contribution of behavioral factors (**Experiment A**) from cumulative academic assessment continuity (**Experiment B**).
3. Provides an accessible interactive web dashboard for exploration, analysis, and real-time prediction.

---

## 4. Objectives

1. **Data Acquisition & Integrity:** Load and validate the official UCI `student-mat.csv` dataset (395 students, 33 attributes) without fabricating missing columns.
2. **Preprocessing Pipeline:** Handle missing/invalid values, encode categorical variables, scale numeric predictors, and isolate an 80:20 train-test split (`random_state = 42`) inside Scikit-learn `Pipeline` objects.
3. **Mathematical Formulation:** Derive Multiple Linear Regression, Degree-2 Polynomial Regression, Pearson Correlation ($r$ and $p$-values), and Least Squares parameter estimation ($SSE$ minimization and Normal Equation verification).
4. **Comparative Experimentation:** Contrast Experiment A (without `G1`, `G2`) and Experiment B (with `G1`, `G2`) across MAE, MSE, RMSE, and $R^2$.
5. **Interactive Dashboard & Testing:** Build the 7-page `STUDENT PERFORMANCE ANALYTICS` Streamlit application and verify functionality with automated Pytest tests.

---

## 5. Existing System

Traditional academic tracking relies primarily on manual spreadsheet thresholds (e.g., flagging students below a fixed attendance or midterm score cutoff). Such manual rules suffer from several drawbacks:
- They evaluate variables in isolation rather than modeling multivariate interactions.
- They cannot quantify expected final scores or uncertainty margins.
- They lack interactive visualizations for exploring correlations across cohorts.

---

## 6. Proposed System

The proposed system (`STUDENT PERFORMANCE ANALYTICS`) automates the entire mathematical modelling lifecycle:
- **Modular Source Code (`Source_Code/`):** Separates preprocessing, mathematical solvers, training, evaluation, prediction validation, and graph generation.
- **Honest Attribute Mapping:** Explicitly maps available UCI attributes (`studytime`, `failures`, `absences` as attendance proxy, `G1`, `G2`, `goout`, `health`, etc.) and excludes unavailable attributes (direct attendance percentage and assignment completion) rather than inventing synthetic columns.
- **Dual-Experiment Pipeline:** Trains and persists models for both Experiment A and Experiment B on the same deterministic split.
- **Interactive Web Dashboard (`app.py`):** Provides 7 functional pages with light/dark theme support, live validated prediction, equation inspection, and downloadable cleaned data.

---

## 7. Literature and Dataset Overview

The benchmark dataset originates from Cortez and Silva (2008), *"Using Data Mining to Predict Secondary School Student Performance"* (University of Minho, Portugal), hosted on the UCI Machine Learning Repository (Dataset ID 320). It contains student achievement records in secondary Mathematics (`student-mat.csv`, 395 students) and Portuguese (`student-por.csv`, 649 students) across two schools: Gabriel Pereira (`GP`) and Mousinho da Silveira (`MS`). Prior literature consistently demonstrates that intermediate period grades (`G1`, `G2`) strongly correlate with final grades (`G3`), while socio-behavioral variables alone exhibit higher variance and lower $R^2$.

---

## 8. Mathematical Background

### 8.1 Multiple Linear Regression
Multiple Linear Regression models a continuous dependent variable $Y$ as a linear combination of $p$ independent predictors $X_1, X_2, \dots, X_p$:
$$Y = a + b_1 X_1 + b_2 X_2 + \dots + b_p X_p + \varepsilon$$
where $a$ is the intercept (baseline value when predictors are zero), $b_j$ represents the partial change in $Y$ for a one-unit increase in $X_j$ holding all other predictors constant, and $\varepsilon$ is the residual error term.

### 8.2 Polynomial Regression
To test nonlinear curvature, degree-2 Polynomial Regression introduces quadratic and interaction terms:
$$Y = b_0 + b_1 X + b_2 X^2$$
Although nonlinear in $X$, the model remains linear in the parameters $(b_0, b_1, b_2)$, allowing estimation via the same Least Squares framework.

### 8.3 Pearson Correlation Coefficient
Pearson's $r \in [-1, +1]$ quantifies linear association between variable $X$ and target $Y$:
$$r = \frac{\sum_{i=1}^{n} (X_i - \bar{X})(Y_i - \bar{Y})}{\sqrt{\sum_{i=1}^{n} (X_i - \bar{X})^2 \sum_{i=1}^{n} (Y_i - \bar{Y})^2}}$$

---

## 9. Mathematical Model Derivation

### 9.1 Least Squares Estimation
Given $n$ training observations arranged into design matrix $\mathbf{X} \in \mathbb{R}^{n \times (p+1)}$ (with a leading column of ones) and target vector $\mathbf{y} \in \mathbb{R}^n$, Ordinary Least Squares (OLS) chooses $\boldsymbol{\beta} = [a, b_1, \dots, b_p]^T$ to minimize the Sum of Squared Errors:
$$SSE(\boldsymbol{\beta}) = \sum_{i=1}^{n} (Y_i - \hat{Y}_i)^2 = \|\mathbf{y} - \mathbf{X}\boldsymbol{\beta}\|_2^2$$

Taking the gradient with respect to $\boldsymbol{\beta}$ and setting it to zero yields the Normal Equations:
$$\nabla_{\boldsymbol{\beta}} SSE = -2\mathbf{X}^T(\mathbf{y} - \mathbf{X}\boldsymbol{\beta}) = \mathbf{0} \implies (\mathbf{X}^T \mathbf{X})\hat{\boldsymbol{\beta}} = \mathbf{X}^T \mathbf{y}$$
When $\mathbf{X}^T\mathbf{X}$ is invertible:
$$\hat{\boldsymbol{\beta}} = (\mathbf{X}^T \mathbf{X})^{-1}\mathbf{X}^T \mathbf{y}$$

### 9.2 Numerical Stability & Actual Derived Equations
Rather than computing $(\mathbf{X}^T\mathbf{X})^{-1}$ directly—which squares the condition number $\kappa(\mathbf{X})$ and degrades precision under collinearity (such as between `G1` and `G2`)—our implementation in `Source_Code/mathematical_model.py` uses SVD/QR least squares (`numpy.linalg.lstsq`).

On the 316-student training fold (`random_state = 42`):
- **Experiment A (Core 5 Behavioral Predictors, No `G1`/`G2`):**
  $$\hat{G3} = 10.9890 + 0.4758(\text{studytime}) - 2.2196(\text{failures}) + 0.0401(\text{absences}) - 0.2195(\text{goout}) - 0.1238(\text{health})$$
  - Training $SSE = 5588.8767$, Residual Standard Error $s_e = 4.2460$, Condition Number $= 54.06$, Max difference vs Normal Equation $= 1.60 \times 10^{-14}$.
- **Experiment B (Core 5 + Previous Grades `G1` and `G2`):**
  $$\hat{G3} = -1.6213 - 0.0712(\text{studytime}) - 0.4558(\text{failures}) + 0.0392(\text{absences}) + 0.1445(G1) + 0.9796(G2)$$
  - Training $SSE = 1075.0126$, Residual Standard Error $s_e = 1.8622$, Condition Number $= 78.97$, Max difference vs Normal Equation $= 1.42 \times 10^{-14}$.
- **Univariate Quadratic Polynomial Checks:**
  - $G2 \to G3$: $\hat{G3} = -0.9838 + 0.9842(G2) + 0.0065(G2^2)$ (Train $SSE = 1159.3370$)
  - $\text{studytime} \to G3$: $\hat{G3} = 9.9888 - 0.4787(\text{studytime}) + 0.2694(\text{studytime}^2)$ (Train $SSE = 6493.1556$)

---

## 10. Dataset Description

- **File:** `Dataset/student-mat.csv` (semicolon-delimited)
- **Dimensions:** 395 rows × 33 columns
- **Data Quality:** 0 missing values, 0 duplicate records, 0 out-of-range anomalies
- **Target Variable (`G3`):** Final Mathematics grade (min = 0, mean = 10.42, max = 20, std = 4.58)
- **Key Predictors:**
  - `studytime`: 1 (<2h), 2 (2–5h), 3 (5–10h), 4 (>10h) weekly (mean = 2.04)
  - `failures`: Past class failures 0–3 (mean = 0.33)
  - `absences`: School absences 0–75 (mean = 5.71) — **used as attendance proxy; direct attendance % is unavailable in UCI data**
  - `G1`: First-period grade 3–19 (mean = 10.91)
  - `G2`: Second-period grade 0–19 (mean = 10.71)
  - Additional behavioral/support attributes: `goout`, `health`, `Medu`, `Fedu`, `schoolsup`, `famsup`, `internet`, `higher`, `activities`, etc.
  - **Assignment completion:** Unavailable in UCI `student-mat.csv` and explicitly excluded rather than fabricated.

---

## 11. Methodology

1. **Inspection & Cleaning:** `load_dataset()` and `clean_dataset()` verify schema, enforce bounds, and export `Dataset/processed_data.csv`.
2. **Leakage-Free Splitting:** `split_data()` applies an 80:20 split (`316` train, `79` test, `random_state = 42`) and blocks `G3` from entering feature sets.
3. **Pipeline Encapsulation:** `ColumnTransformer` handles median imputation + `StandardScaler` for numeric features and most-frequent imputation + `OneHotEncoder(drop="first")` for categoricals, fitted strictly on the training set.
4. **Model Training:** Simple Linear, Multiple Linear (Core 5 & Full), and Degree-2 Polynomial Regression models are trained across Experiments A and B.
5. **Evaluation & Persistence:** Models are scored on the identical 79-student test set and saved to `Models/`.

---

## 12. System Architecture

```text
[student-mat.csv] --> [data_preprocessing.py] --> [80:20 Split (seed=42)]
                                                         |
        +------------------------------------------------+
        v                                                v
[mathematical_model.py]                         [train_model.py]
(OLS, Poly, Pearson r)                          (Scikit-learn Pipelines)
        |                                                |
        +-------------------+----------------------------+
                            v
                 [Models/*.pkl & JSON]
                            |
        +-------------------+--------------------+
        v                                        v
[visualization.py -> Graphs/]        [prediction.py -> app.py Dashboard]
```

---

## 13. Implementation

The codebase comprises six modular Python files under `Source_Code/`, the Streamlit UI in `app.py`, and tests in `tests/test_prediction.py`:
- `Source_Code/data_preprocessing.py`: Data loading, domain validation, and `ColumnTransformer` factory.
- `Source_Code/mathematical_model.py`: Numerically stable `fit_least_squares()`, `fit_univariate_polynomial()`, and `compute_correlation_analysis()`.
- `Source_Code/evaluation.py`: Explicit NumPy implementations of MAE, MSE, RMSE, SSE, and $R^2$.
- `Source_Code/train_model.py`: Trains all 8 model configurations across Experiments A & B and writes `Models/linear_model.pkl`, `Models/polynomial_model.pkl`, and experiment-specific bundles.
- `Source_Code/prediction.py`: Validates input types, bounds, and missingness; produces bounded [0, 20] predictions with 95% residual intervals.
- `Source_Code/visualization.py`: Generates all 10 high-resolution PNG graphs in `Graphs/`.
- `app.py`: Interactive 7-page Streamlit dashboard (`Home`, `Dataset Explorer`, `Mathematical Modelling`, `Performance Analysis`, `Student Prediction`, `Model Evaluation`, `About Project`).

---

## 14. Results and Discussion

### 14.1 Pearson Correlation Results (n = 395)
| Feature | Pearson $r$ | $p$-value | Significant ($p < 0.05$) | Interpretation |
| :--- | :---: | :---: | :---: | :--- |
| `G2` | +0.9049 | 7.63e-148 | Yes | Strong positive |
| `G1` | +0.8015 | 9.00e-90 | Yes | Strong positive |
| `failures` | -0.3604 | 1.47e-13 | Yes | Weak negative |
| `Medu` | +0.2171 | 1.34e-05 | Yes | Weak positive |
| `age` | -0.1616 | 1.27e-03 | Yes | Very weak negative |
| `Fedu` | +0.1525 | 2.38e-03 | Yes | Very weak positive |
| `goout` | -0.1328 | 8.23e-03 | Yes | Very weak negative |
| `studytime` | +0.0978 | 0.0521 | No | Very weak positive |
| `health` | -0.0613 | 0.2239 | No | Very weak negative |
| `absences` | +0.0342 | 0.4973 | No | Very weak positive |

### 14.2 Experiment A vs Experiment B Evaluation Table (Test Set, n = 79)
| Experiment | Model | Features | Train $R^2$ | Test MAE | Test MSE | Test RMSE | Test $R^2$ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Exp A (No G1/G2) | Multiple Linear (Full Behavioral) | 30 | 0.2888 | 3.3953 | 17.6037 | 4.1957 | 0.1415 |
| Exp A (No G1/G2) | Simple Linear (`failures`) | 1 | 0.1397 | 3.4755 | 18.8756 | 4.3446 | 0.0795 |
| Exp A (No G1/G2) | Multiple Linear (Core 5) | 5 | 0.1580 | 3.5128 | 19.3878 | 4.4032 | 0.0545 |
| Exp A (No G1/G2) | Polynomial Deg-2 (Core 5) | 5 | 0.2720 | 3.8774 | 22.9470 | 4.7903 | -0.1191 |
| Exp B (With G1/G2) | Simple Linear (`G2`) | 1 | 0.8243 | 1.2087 | 4.2162 | 2.0533 | 0.7944 |
| Exp B (With G1/G2) | Multiple Linear (Core 5 + G1/G2) | 5 | 0.8380 | 1.3394 | 4.4665 | 2.1134 | 0.7822 |
| Exp B (With G1/G2) | Polynomial Deg-2 (Core 5 + G1/G2) | 5 | 0.8681 | 1.3685 | 4.4925 | 2.1195 | 0.7809 |
| Exp B (With G1/G2) | Multiple Linear (Full + G1/G2) | 32 | 0.8656 | 1.6467 | 5.6566 | 2.3784 | 0.7241 |

**Key Insights:**
1. **Why Previous Grades Transform Accuracy:** `G1` and `G2` measure cumulative domain mastery on the identical 0–20 scale. Including them reduces test RMSE by ~50% (from `4.1957` to `2.0533–2.1134`) and raises $R^2$ from `0.1415` to `0.7822–0.7944`.
2. **Overfitting in High-Variance Polynomials:** In Experiment A, Degree-2 Polynomial Regression increases Train $R^2$ from `0.1580` to `0.2720`, yet Test $R^2$ drops to `-0.1191` because 20 quadratic/interaction terms fit noise on weak behavioral predictors.
3. **Why `absences` Shows Slight Positive Linear Coefficient:** Several students who scored `G3 = 0` (likely non-submission/dropout) have `absences = 0` recorded in the dataset, flattening the linear slope.

---

## 15. Graphical Analysis

All 10 diagnostic and analytical charts were generated via `Source_Code/visualization.py` and stored in `Graphs/`:
1. `Graphs/01_study_time_vs_final_grade.png` — Boxplot and strip distribution across the four weekly study categories.
2. `Graphs/02_previous_grade_vs_final_grade.png` — Linear trend plots showing strong `G1` ($r = 0.80$) and `G2` ($r = 0.90$) alignment with `G3`.
3. `Graphs/03_absences_vs_final_grade.png` — Scatter and trend plot for `absences` as the UCI attendance proxy.
4. `Graphs/04_correlation_heatmap.png` — Full Pearson correlation matrix across 13 numerical variables.
5. `Graphs/05_actual_vs_predicted.png` — Side-by-side test-set accuracy comparison of Experiment A vs Experiment B against the ideal $y = x$ line.
6. `Graphs/06_regression_line_graph.png` — Degree-1 Linear vs Degree-2 Quadratic curve on `G2 -> G3`.
7. `Graphs/07_residual_distribution.png` — Residual histogram and residuals-vs-predicted diagnostic plot.
8. `Graphs/08_model_comparison.png` — Horizontal bar comparison of Test RMSE and Test $R^2$ across all 8 models.
9. `Graphs/09_feature_coefficients.png` — Standardized coefficient importance for Experiment A (`failures` dominant negative) and Experiment B (`G2` dominant positive).
10. `Graphs/10_student_performance_distribution.png` — Grade histograms for `G1`, `G2`, and `G3` illustrating the `G3 = 0` cluster.

---

## 16. Model Evaluation

Every metric is implemented from first principles in `Source_Code/evaluation.py`:
- $MAE = \frac{1}{n}\sum |Y_i - \hat{Y}_i|$
- $MSE = \frac{1}{n}\sum (Y_i - \hat{Y}_i)^2$
- $RMSE = \sqrt{MSE}$
- $R^2 = 1 - \frac{SS_{res}}{SS_{tot}}$

Automated testing in `tests/test_prediction.py` confirms all 10 unit and integration checks pass (`10 passed`), covering dataset loading, missing-value imputation, data-leakage blocking, Least Squares exactness, prediction validity in `[0, 20]`, invalid input rejection, and Streamlit startup.

---

## 17. Advantages

- **Interpretability:** Closed-form regression equations make every predictor's effect transparent.
- **Zero Data Leakage:** All transformations remain inside Scikit-learn `Pipeline` objects fitted strictly on training data.
- **Numerical Rigor:** SVD/QR least squares prevents ill-conditioned matrix inversion errors.
- **Usability:** Responsive Streamlit dashboard with clear explanations and strict input validation.

---

## 18. Limitations

- **Missing Attributes:** UCI `student-mat.csv` lacks explicit attendance percentage and assignment completion columns.
- **Sample Size:** 395 records limit the generalization of high-degree polynomials and 32-feature models.
- **Zero-Inflation at `G3 = 0`:** Non-zero `G1` students who later score `G3 = 0` create negative tail residuals in continuous linear models.

---

## 19. Future Scope

- Collect genuine institutional attendance percentage and assignment completion logs as a separately labelled dataset.
- Apply Ridge/Lasso ($L_2$/$L_1$) regularization with $k$-fold cross-validation to handle correlated predictors and reduce variance in Experiment A.
- Evaluate two-stage hurdle models (classifying `G3 = 0` risk first, then regressing passing grades) and extend the pipeline to `student-por.csv`.

---

## 20. Conclusion

This project demonstrates that mathematical modelling—grounded in Ordinary Least Squares, Correlation Analysis, and Polynomial Regression—provides clear, quantitative insight into academic performance. By conducting honest dual experiments (Experiment A without `G1`/`G2` vs Experiment B with `G1`/`G2`), the system both quantifies behavioral influences (`failures`, `studytime`, `goout`) and confirms that prior examination mastery (`G2`, `G1`) drives accurate final grade prediction (`R² = 0.7822–0.7944`, `RMSE = 2.05–2.11`).

---

## 21. References

1. Cortez, P., & Silva, A. M. G. (2008). *Using Data Mining to Predict Secondary School Student Performance*. Proceedings of 5th Future Business Technology Conference (FUBUTEC), Porto, Portugal. UCI Dataset ID 320: https://archive.ics.uci.edu/dataset/320/student+performance
2. Pedregosa, F., et al. (2011). *Scikit-learn: Machine Learning in Python*. Journal of Machine Learning Research, 12, 2825–2830.
3. Strang, G. (2016). *Introduction to Linear Algebra* (5th ed.). Wellesley-Cambridge Press (Least Squares & QR/SVD).
4. McKinney, W. (2010). *Data Structures for Statistical Computing in Python*. Proceedings of the 9th Python in Science Conference (Pandas).
5. Streamlit Documentation: https://docs.streamlit.io/
