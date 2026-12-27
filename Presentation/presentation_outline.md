# Student Academic Performance Prediction Using Mathematical Modelling

**BTech 2nd-Year CSE Academic Project — 12-Slide Presentation Outline**

---

## Slide 1: Title Slide
- **Title:** Student Academic Performance Prediction Using Mathematical Modelling
- **Subtitle:** Predicting Student Examination Performance Using Multiple Linear Regression and Mathematical Analysis
- **Application:** `STUDENT PERFORMANCE ANALYTICS` (Interactive Streamlit Dashboard)
- **Level / Category:** BTech 2nd Year CSE | Mathematical Modelling / Data Science / Predictive Analytics

---

## Slide 2: Introduction
- Academic performance prediction uses mathematical equations and historical student data to estimate final examination marks.
- Helps educators understand how study habits, prior assessments, absences, and past failures interact.
- Moves beyond intuition to quantitative, reproducible evidence using Linear Algebra, Statistics, and Scikit-learn pipelines.

---

## Slide 3: Problem Statement
- Universities and schools often identify at-risk students only after final examinations conclude.
- Raw grade sheets and behavioral records are rarely synthesized into interpretable mathematical predictors.
- **Challenge:** Build an accurate, leakage-free, and beginner-friendly mathematical modelling system that predicts final examination marks (`G3`, 0–20 scale) and explains *why* each factor matters.

---

## Slide 4: Project Objectives
1. Inspect, validate, and preprocess the official UCI Student Performance Mathematics dataset (`student-mat.csv`).
2. Derive **Multiple Linear Regression** and **Polynomial Regression** models via the **Least Squares Method**.
3. Quantify feature relationships using **Pearson Correlation Analysis** ($r$ and $p$-values).
4. Compare **Experiment A** (behavioral/demographic factors without `G1`, `G2`) against **Experiment B** (including `G1` & `G2`).
5. Deliver an interactive, tested **Streamlit dashboard** for live prediction and visual analytics.

---

## Slide 5: Dataset Overview
- **Source:** Official UCI Machine Learning Repository (`student-mat.csv`, Cortez & Silva, 2008).
- **Dimensions:** 395 student records × 33 attributes (0 missing values, 0 duplicates).
- **Key Attributes Used:**
  - `studytime` (1–4 weekly hours), `failures` (0–3 past failures), `absences` (0–75; attendance proxy), `goout`, `health`
  - `G1`, `G2` (1st and 2nd period grades, 0–20), `G3` (Final grade target, 0–20)
- **Data Integrity Note:** Direct *attendance %* and *assignment completion* columns are absent from UCI `student-mat.csv` and are not fabricated.

---

## Slide 6: Mathematical Modelling Framework
- **Model 1 — Multiple Linear Regression:** $Y = a + b_1 X_1 + b_2 X_2 + \dots + b_p X_p$
- **Model 2 — Polynomial Regression (Degree 2):** $Y = b_0 + b_1 X + b_2 X^2$ (evaluates nonlinear curvature)
- **Model 3 — Pearson Correlation ($r$):** Measures linear direction & strength ($G2: r = 0.9049$, $G1: r = 0.8015$, $failures: r = -0.3604$)
- **Model 4 — Least Squares Method:** Minimizes $SSE = \sum_{i=1}^n (Y_i - \hat{Y}_i)^2$ via numerically stable QR/SVD (`np.linalg.lstsq`), matching $\hat{\beta} = (X^T X)^{-1} X^T Y$ to $1.42 \times 10^{-14}$.

---

## Slide 7: Regression Equations (Derived Results)
- **Experiment A (Core 5 Behavioral Only, No G1/G2):**
  $$\hat{G3} = 10.9890 + 0.4758(\text{studytime}) - 2.2196(\text{failures}) + 0.0401(\text{absences}) - 0.2195(\text{goout}) - 0.1238(\text{health})$$
- **Experiment B (Core 5 + Previous Grades G1/G2):**
  $$\hat{G3} = -1.6213 - 0.0712(\text{studytime}) - 0.4558(\text{failures}) + 0.0392(\text{absences}) + 0.1445(G1) + 0.9796(G2)$$
- **Univariate Quadratic Check ($G2 \to G3$):**
  $$\hat{G3} = -0.9838 + 0.9842(G2) + 0.0065(G2^2)$$

---

## Slide 8: System Architecture
- **Data Layer:** `Dataset/student-mat.csv` $\to$ `data_preprocessing.py` (validation, cleaning, 80:20 split `random_state=42`, `ColumnTransformer` inside `Pipeline`).
- **Mathematical & ML Layer:** `mathematical_model.py`, `train_model.py`, `evaluation.py` $\to$ persisted `.pkl` pipelines in `Models/`.
- **Inference & UI Layer:** `prediction.py` (strict input validation + 0–20 range enforcement) $\to$ `app.py` (7-page Streamlit dashboard).
- **Verification Layer:** `tests/test_prediction.py` (Pytest automated verification).

---

## Slide 9: Implementation Highlights
- **Leakage Prevention:** Imputers, scalers, and `OneHotEncoder` fitted strictly on the 316-student training fold.
- **Experiment Design:** Identical 80:20 test set ($n = 79$) across Simple Linear, Multiple Linear, and Degree-2 Polynomial models.
- **Generated Assets:** 10 labelled Matplotlib/Seaborn charts in `Graphs/`, executed Jupyter Notebook, and interactive Plotly charts in `app.py`.

---

## Slide 10: Results and Graphical Analysis
| Experiment | Model | Test MAE | Test RMSE | Test $R^2$ |
| :--- | :--- | :---: | :---: | :---: |
| Exp A (No G1/G2) | Multiple Linear (Full Behavioral, 30 feat.) | 3.3953 | 4.1957 | 0.1415 |
| Exp A (No G1/G2) | Simple Linear (`failures`) | 3.4755 | 4.3446 | 0.0795 |
| Exp A (No G1/G2) | Multiple Linear (Core 5) | 3.5128 | 4.4032 | 0.0545 |
| Exp A (No G1/G2) | Polynomial Deg-2 (Core 5) | 3.8774 | 4.7903 | -0.1191 |
| Exp B (With G1/G2) | Simple Linear (`G2`) | 1.2087 | 2.0533 | 0.7944 |
| Exp B (With G1/G2) | Multiple Linear (Core 5 + G1/G2) | 1.3394 | 2.1134 | 0.7822 |
| Exp B (With G1/G2) | Polynomial Deg-2 (Core 5 + G1/G2) | 1.3685 | 2.1195 | 0.7809 |

- **Key Finding:** Including prior term grades (`G1`, `G2`) increases test $R^2$ from `0.1415` to `0.7822–0.7944` and halves RMSE.

---

## Slide 11: Advantages and Limitations
- **Advantages:** Transparent mathematical equations, zero data leakage, strict input validation, real-time dashboard predictions, modular testable code.
- **Limitations:** No direct attendance % or assignment completion columns in UCI data; modest sample size ($n = 395$); zero-grade (`G3 = 0`) cluster causes minor residual skewness; Degree-2 polynomial overfits in Experiment A ($R^2 = -0.1191$).

---

## Slide 12: Conclusion and Future Scope
- **Conclusion:** Multiple Linear Regression provides an interpretable, accurate baseline (`R² = 0.7822`, `RMSE = 2.11` with `G1/G2`) while Experiment A honestly demonstrates the predictive limits of behavioral-only surveys (`R² = 0.1415`).
- **Future Scope:** Integrate institutional LMS attendance % and assignment logs, evaluate Ridge/Lasso regularization with k-fold CV, and extend to `student-por.csv` multi-subject cohorts.
