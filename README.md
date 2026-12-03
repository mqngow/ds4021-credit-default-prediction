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
- **Student 3 — Magnus**: ONE Neural Network implemented and trained in **PyTorch** (`neural_network.ipynb`).
