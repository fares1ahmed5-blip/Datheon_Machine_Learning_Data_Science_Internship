# Datheon Academy — Machine Learning & Data Science Internship

Project work for the Datheon Academy **Machine Learning & Data Science Internship**
(application ID `DT-2026-WYHI1`, Batch 01).

Three of the four program tasks are implemented as self-contained Jupyter notebooks. Every notebook in
`notebooks/` is committed **already executed**: the metrics, tables and figures you see in it are the real output of
running that code, and the same numbers are written to `reports/` by the notebook itself. Nothing is hand-typed.

## Tasks

| # | Task | Dataset | Models | Headline result |
|---|------|---------|--------|-----------------|
| 1 | Multi-class benchmark classification (Iris) | `data/iris.csv` (150 rows, 3 classes) | Logistic Regression, Decision Tree | 5-fold CV accuracy 0.958 (LR) vs 0.942 (DT) |
| 2 | Real estate price prediction (Ridge & Lasso) | `data/housing.csv` (California Housing, 20,640 rows) | OLS, Ridge (L2), Lasso (L1) | best test R² 0.600 / RMSE $72,390 (Lasso (L1)) |
| 3 | Customer churn classifier (Random Forest & XGBoost) | `data/telco_churn.csv` (7,032 rows after cleaning, 26.6% churn) | Random Forest, XGBoost, with class weighting and SMOTE | hold-out ROC-AUC 0.831 (XGBoost + SMOTE) |

### Task 1 — Multi-Class Benchmark Classification Pipeline (Iris)

`notebooks/01_iris_classification.ipynb` — `StandardScaler`, stratified 80/20 split, Logistic Regression and
Decision Tree (`max_depth=4`), accuracy / precision / recall / F1 per class, confusion-matrix heatmaps, and a
decision-boundary plot in a 2-D PCA projection.

| Model | Hold-out accuracy | Hold-out F1 (macro) | 5-fold CV accuracy | 5-fold CV F1 (macro) |
|-------|------------------|---------------------|--------------------|----------------------|
| Logistic Regression | 0.9333 | 0.9333 | 0.9583 ± 0.0264 | 0.9580 ± 0.0268 |
| Decision Tree | 0.9333 | 0.9333 | 0.9417 ± 0.0204 | 0.9410 ± 0.0210 |

### Task 2 — Real Estate Housing Price Prediction (Ridge & Lasso)

`notebooks/02_california_housing_regression.ipynb` — median imputation of `total_bedrooms`, engineered features
(rooms per household, bedroom ratio, population per household, income × rooms), correlation heatmap and
multicollinearity handling, one-hot encoded `ocean_proximity`, `GridSearchCV` over alpha for Ridge and Lasso,
predicted-vs-actual and residual plots.

| Model | Best alpha | CV RMSE | Test RMSE | Test MAE | Test R² |
|-------|-----------|---------|-----------|----------|---------|
| OLS | — | — | $72,440 | $50,822 | 0.600 |
| Ridge (L2) | 1.0 | $67,798 | $72,446 | $50,827 | 0.599 |
| Lasso (L1) | 100.0 | $67,799 | $72,390 | $50,778 | 0.600 |

The three linear models land within about $60 of each other on test RMSE: on this feature set the shrinkage is a
small effect, and the notebook says so rather than claiming a win. The target is capped at $500,001 in the source
data, which limits every model's ceiling.

### Task 3 — Predictive Customer Churn Classifier (Random Forest & XGBoost)

`notebooks/03_customer_churn_classifier.ipynb` — `TotalCharges` coerced to numeric (11 blanks dropped),
`OneHotEncoder` + `StandardScaler`, churn at 26.6% so accuracy is not the metric that matters, four imbalance
strategies compared with 5-fold stratified CV on the training set only, then a hold-out evaluation with ROC curves,
a confusion matrix and top-10 feature importances.

| Model | CV ROC-AUC | Hold-out ROC-AUC | Churn recall | Churn F1 |
|-------|-----------|------------------|--------------|----------|
| RandomForest + class_weight | 0.8407 ± 0.0053 | 0.8256 | 0.628 | 0.592 |
| RandomForest + SMOTE | 0.8371 ± 0.0087 | 0.8238 | 0.615 | 0.593 |
| XGBoost + scale_pos_weight | 0.8431 ± 0.0045 | 0.8280 | 0.765 | 0.612 |
| XGBoost + SMOTE | 0.8413 ± 0.0071 | 0.8305 | 0.610 | 0.598 |

The four models are close (CV ROC-AUC 0.837–0.843); the XGBoost variants sit at the top of the hold-out
ranking, and `scale_pos_weight` buys the most churn recall at the cost of precision.

## Repository layout

```
.
├── data/                 # datasets used by the notebooks, checked in so the notebooks run offline
│   ├── iris.csv
│   ├── housing.csv
│   └── telco_churn.csv
├── notebooks/            # one executed notebook per task
│   ├── 01_iris_classification.ipynb
│   ├── 02_california_housing_regression.ipynb
│   └── 03_customer_churn_classifier.ipynb
├── reports/              # metrics and figures exported by the notebooks themselves
│   ├── task1_metrics.json / .csv, task1_cv_metrics.csv
│   ├── task2_metrics.json / .csv
│   ├── task3_metrics.json / .csv, task3_cv_metrics.csv
│   └── figures/          # every plot used in the notebooks, as PNG
├── requirements.txt
└── README.md
```

## Running it

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab                      # or: jupyter nbconvert --to notebook --execute --inplace notebooks/*.ipynb
```

The notebooks resolve paths relative to the repository root whether Jupyter is started in the root or in
`notebooks/`.

## Method notes

- A single `random_state=42` is threaded through every split, model and resampler, so the committed numbers reproduce.
- Preprocessing lives inside `Pipeline`/`ColumnTransformer`, so scalers and encoders are fitted per fold; SMOTE runs
  inside the cross-validation folds only, never on the validation data.
- Datasets are the ones the task pack points to (Iris starter CSV) plus the standard public California Housing and
  IBM Telco Customer Churn tables.
- Where a result is unremarkable (Task 2's near-tie between OLS, Ridge and Lasso) the notebook reports it as it is.
