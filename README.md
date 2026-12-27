# Student Academic Performance Prediction Using Mathematical Modelling

**Subtitle:** Predicting Student Examination Performance Using Multiple Linear Regression and Mathematical Analysis  
**Academic Level:** BTech 2nd Year (CSE)  
**Dashboard Name:** `STUDENT PERFORMANCE ANALYTICS`

---

## Project Overview

This project develops an interpretable mathematical modelling system to predict student final Mathematics examination grades (`G3`, on a 0–20 scale) using the official [UCI Student Performance Dataset](https://archive.ics.uci.edu/dataset/320/student+performance) (`student-mat.csv`, 395 records, 33 attributes).

It implements **Multiple Linear Regression**, **Polynomial Regression (Degree 2)**, **Pearson Correlation Analysis**, and the **Least Squares Method** from mathematical first principles, wrapped inside leakage-free Scikit-learn `Pipeline` workflows and served through an interactive 7-page **Streamlit** dashboard.

### Experiment Design
- **Experiment A (Behavioral & Demographic Only — No `G1`/`G2`):** Predicts `G3` without prior period grades (`Best Test R² = 0.1415`, `RMSE = 4.1957`).
- **Experiment B (With Previous Grades `G1` & `G2`):** Predicts `G3` using prior period grades plus behavioral features (`Test R² = 0.7822–0.7944`, `RMSE = 2.0533–2.1134`).

---

## Folder Structure

```text
.
├── app.py                              # 7-page interactive Streamlit dashboard
├── Dataset/
│   ├── student-mat.csv                 # Official UCI Mathematics dataset (395 x 33)
│   ├── student-por.csv                 # Official UCI Portuguese archive file
│   ├── student.txt                     # Official UCI attribute documentation
│   └── processed_data.csv              # Validated and cleaned dataset
├── Source_Code/
│   ├── data_preprocessing.py           # Loading, inspection, cleaning, 80:20 split, ColumnTransformer
│   ├── mathematical_model.py           # OLS (QR/SVD), Normal Equation check, Polynomials, Pearson r
│   ├── train_model.py                  # Trains Experiment A & B models and saves .pkl artifacts
│   ├── prediction.py                   # Strict input validation and real-model prediction API
│   ├── evaluation.py                   # MAE, MSE, RMSE, R², SSE from first principles
│   └── visualization.py                # Generates all 10 analytical & evaluation graphs
├── Models/
│   ├── linear_model.pkl                # Core Multiple Linear Regression pipeline (Exp B)
│   ├── polynomial_model.pkl            # Degree-2 Polynomial Regression pipeline (Exp B)
│   ├── experiment_a_linear.pkl         # Full Behavioral Multiple Linear Regression (Exp A)
│   ├── experiment_a_core_linear.pkl    # Core 5 Behavioral Multiple Linear Regression (Exp A)
│   ├── experiment_a_poly.pkl           # Degree-2 Polynomial Regression (Exp A)
│   ├── experiment_b_linear.pkl         # Full Feature Multiple Linear Regression (Exp B)
│   └── training_summary.json           # Persisted metrics, equations, and test predictions
├── Graphs/                             # 10 high-resolution PNG charts
├── Notebooks/
│   └── academic_performance_analysis.ipynb
├── Reports/
│   └── project_report.md               # Complete 21-chapter academic report
├── Presentation/
│   └── presentation_outline.md         # 12-slide BTech project presentation outline
├── tests/
│   └── test_prediction.py              # Automated Pytest verification suite
├── pytest.ini
├── requirements.txt
└── .gitignore
```

---

## Installation & Execution

### 1. Install Dependencies
```bash
pip3 install -r requirements.txt
```

### 2. Run Data Preprocessing
```bash
python3 -m Source_Code.data_preprocessing
```

### 3. Train All Models (Experiment A & Experiment B)
```bash
python3 -m Source_Code.train_model
```

### 4. Generate All 10 Visualizations
```bash
python3 -m Source_Code.visualization
```

### 5. Run Automated Tests
```bash
pytest -v
```

### 6. Launch the Interactive Streamlit Dashboard
```bash
streamlit run app.py
```

### 7. Open the Jupyter Notebook
```bash
jupyter notebook Notebooks/academic_performance_analysis.ipynb
```
