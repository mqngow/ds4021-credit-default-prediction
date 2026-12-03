# DS 4021 Credit Default Prediction

Source dataset: [Default of Credit Card Clients Dataset](https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset) (`UCI_Credit_Card.csv`, 30,000 rows, 25 columns).

## Data Files (`Data/`)

- `UCI_Credit_Card.csv` (2.73 MB): Full raw dataset (`30,000` observations).
- `development_set.csv` (2.81 MB): 80% stratified split (`24,000` observations) used for exploratory analysis, preprocessing, feature engineering, model training, and cross-validation.
- `reporting_set.csv` (719 KB): **20% stratified holdout reporting set (`6,000` observations)**. **Must remain untouched until the project's final evaluation phase.**

## Split Configuration

Generated reproducibly by `prepare_data_and_eda.py`:
- Method: `sklearn.model_selection.train_test_split`
- `test_size = 0.20`
- `random_state = 42`
- `stratify = default.payment.next.month` (preserving the `22.12%` default rate across both splits)

## Model Assignments (Group of Three)

- **Student 1 — Toby**: Penalized linear model (Ridge, Lasso, or ElasticNet Logistic Regression) **AND** Support Vector Machine (SVM).
- **Student 2 — William**: Two ensemble methods — one Bagging-type model (e.g., Random Forest) **AND** one Boosting-type model (e.g., Gradient Boosting).
- **Student 3 — Magnus**: ONE Neural Network implemented and trained in **PyTorch** (`NOTEBOOKS/neural_network.ipynb`).

## Shared Evaluation Protocol & Metrics

To ensure an equal comparison across all five models in the Group Component, every group member should follow the same validation setup:

- **Training / Validation Data**: Use **only** `Data/development_set.csv` (`24,000` rows). Do **not** use `Data/reporting_set.csv` (`6,000` rows) for training, preprocessing, or hyperparameter tuning.
- **Agreed-Upon Comparison Metrics** (report 5-fold CV **Mean ± SD**, plus aggregated out-of-fold Confusion Matrix):
  - **ROC-AUC** *(primary discrimination metric)*
  - **PR-AUC (Average Precision)** *(minority-class discrimination on imbalanced data)*
  - **Recall (Sensitivity, Default Class = 1)**
  - **Precision (Default Class = 1)**
  - **F1-Score (Default Class = 1)**
  - **Accuracy**
  - **Confusion Matrix** *(out-of-fold counts and/or row percentages)*

*(Note: Model-specific diagnostics such as Log-Loss or Specificity may be reported optionally in individual notebooks, but are not required for cross-model comparison since models like uncalibrated SVM do not output probabilities.)*
