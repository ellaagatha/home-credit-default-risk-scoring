# Home Credit Default Risk — End-to-End Credit Scoring & Explainable AI Pipeline

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![LightGBM](https://img.shields.io/badge/Model-LightGBM%20%2B%20Optuna-green.svg)](https://lightgbm.readthedocs.io/)
[![Explainability](https://img.shields.io/badge/XAI-SHAP%20Waterfall-orange.svg)](https://shap.readthedocs.io/)

## Project Overview
This repository implements an industry-standard **Credit Risk Scoring System** built on the **Home Credit Default Risk** dataset (`307,511` loan applications with an `8.07%` default prevalence). Beyond baseline classification, this pipeline incorporates multi-table relational feature engineering, leak-free 5-fold stratified cross-validation, Bayesian hyperparameter tuning (**Optuna**), post-hoc **Isotonic Probability Calibration**, banking scorecard metrics (**Gini Coefficient** and **KS-Statistic**), asymmetric business cost thresholding, and an interactive **Local SHAP Waterfall** underwriting simulator.

---

## Dataset Source & Setup
The raw dataset is publicly hosted on Kaggle and is excluded from this repository due to GitHub file size limits:
* **Dataset Link:** [Home Credit Default Risk — Kaggle Competition](https://www.kaggle.com/competitions/home-credit-default-risk)
* **Author / Provider:** Home Credit Group (2018)

### Instructions to Reproduce:
1. Download the dataset files from the Kaggle link above.
2. Place the CSV files into the `./data/` directory:
   * `application_train.csv` *(Required)*
   * `application_test.csv` *(Optional — for batch inference)*
   * `bureau.csv` *(Optional — external credit bureau aggregations)*
   * `previous_application.csv` *(Optional — historical loan application aggregations)*
   * `installments_payments.csv` *(Optional — repayment delinquency & DPD aggregations)*

---

## Repository Structure
```text
home-credit-default-risk-scoring/
├── data/                        # Place Kaggle CSV files here (ignored by Git)
│   └── .gitkeep
├── notebooks/
│   ├── Home_Credit_Default_Risk_Industrial_Pipeline.ipynb
│   └── home_credit_artifacts/   # Generated models (.joblib), calibrator, and metadata (ignored by Git)
├── app.py                       # FastAPI REST API for real-time credit risk scoring
├── .gitignore
├── requirements.txt
└── README.md
```

---

## Key Technical Highlights
1. **Multi-Table Relational Feature Engineering (`SK_ID_CURR`):**
   * Cleans systemic anomalies (`DAYS_EMPLOYED = 365243` $\rightarrow$ `NaN`) and engineers financial debt-to-income ratios and external bureau score aggregations (`EXT_SOURCE_MEAN`, `EXT_SOURCE_STD`, `EXT_SOURCE_PROD`).
   * Aggregates historical credit utilization, prior refusal rates, and installment Days Past Due (`DPD`) across `bureau.csv`, `previous_application.csv`, and `installments_payments.csv`.
2. **Leak-Free 5-Fold Stratified Cross-Validation & Optuna Tuning:**
   * Imputers, scalers, and encoders are fitted strictly within each training fold to prevent validation leakage.
   * Tunes LightGBM hyperparameters via **Optuna** TPE sampler to maximize out-of-fold ROC-AUC.
3. **Credit Scorecard Metrics & Probability Calibration:**
   * Evaluates discrimination using **ROC-AUC**, **Gini Coefficient** ($2 \times \text{AUC} - 1$), **Kolmogorov-Smirnov (KS) Statistic**, and **PR-AUC**.
   * Calibrates predicted default probabilities via **Isotonic Regression** (`CalibratedClassifierCV`) to minimize **Brier Score** before financial cost optimization.
4. **Cost-Sensitive Underwriting & Local SHAP Explainability:**
   * Minimizes expected lending loss ($\text{Total Cost} = 5 \times \text{FN} + 1 \times \text{FP}$) to determine optimal approval/rejection cutoffs.
   * Includes an interactive `ipywidgets` simulator rendering **Local SHAP Waterfall** plots for individual applicant auditability.

---

## Quick Start
1. Clone & Install Depedencies
```bash
git clone [https://github.com/ellaagatha/home-credit-default-risk-scoring.git](https://github.com/ellaagatha/home-credit-default-risk-scoring.git)
cd home-credit-default-risk-scoring
pip install -r requirements.txt
```

2. Run the FastAPI Scoring Services
```bash
uvicorn app:app --reload
```
   Open http://127.0.0.1:8000/docs in your browser to test the interactive Swagger UI (POST /predict).

   Example Request (POST /predict):
   {
   "EXT_SOURCE_MEAN": 0.52,
   "EXT_SOURCE_STD": 0.12,
   "AMT_INCOME_TOTAL": 180000,
   "AMT_CREDIT": 450000,
   "AMT_ANNUITY": 25000,
   "DAYS_BIRTH": -12000,
   "DAYS_EMPLOYED": -1500
   }

   Example Response:
   {
   "default_probability": 0.0598,
   "threshold_used": 0.15,
   "decision": "APPROVE",
   "risk_level": "LOW"
   }

3. Run the Training Pipeline (Optional)
```bash
jupyter notebook notebooks/Home_Credit_Default_Risk_Industrial_Pipeline.ipynb
```