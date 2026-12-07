# DS 4021 Credit Default Prediction

**Group:** Magnus, Toby, William · DS 4021 Machine Learning

**Research question:** How effectively can we predict next-month credit card default among Taiwanese cardholders across different machine learning models, and which model achieves the strongest discrimination and recall on imbalanced default data?

**Dataset:** [Default of Credit Card Clients](https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset) (UCI, via Kaggle). It covers 30,000 cardholders, 23 features and a binary target (`default.payment.next.month`, 22.12% defaults).

**Headline result:** Five tuned models were compared with 5-fold cross-validation. **Histogram Gradient Boosting** was selected (CV ROC-AUC 0.787). On the untouched reporting set it scored **ROC-AUC 0.783 and PR-AUC 0.560**, and at a tuned threshold it caught **59% of defaulters**. See [`final_report.pdf`](final_report.pdf).

## Contents of This Repository

### Section 1: Software and Platform

Each notebook was run by its author on their own machine, so library versions differ slightly between notebooks (versions as printed in each notebook's output).

| Notebook | Python | scikit-learn | pandas | numpy | Other |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `descriptive_analysis.ipynb`, `random_forest_and_gradient_boosting.ipynb`, `final_reporting_set_evaluation.ipynb` (William) | 3.13.5 | 1.8.0 | 2.3.2 | 2.3.3 | matplotlib 3.10.6, seaborn 0.13.2 |
| `logistic_regression_and_svm.ipynb` (Toby) | 3.13.11 | 1.9.0 | 3.0.3 | 2.5.1 | matplotlib 3.11.0, seaborn 0.13.2 |
| `neural_network.ipynb` (Magnus) | 3.12.0 | 1.9.1 | 3.0.6 | 2.5.3 | PyTorch 2.14.1 (CPU), matplotlib 3.11.2, seaborn 0.13.2 |

- **Environment:** Jupyter notebooks (`.ipynb`) run with `ipykernel`. `prepare_data_and_eda.py` is a plain Python script.
- **Operating system:** macOS 14 (Sonoma) for William's notebooks. The code is plain Python and also runs on Windows and Linux.

No GPU is required. Every notebook sets `random_state` / seeds to `42` and runs top to bottom from either the repository root or `NOTEBOOKS/`.

### Section 2: Map of the Documentation

```
ds4021-credit-default-prediction/
├── README.md                                   # This file
├── final_report.pdf                            # 2-page final report (intro, methods, results, discussion)
├── prepare_data_and_eda.py                     # Reproducible 80/20 stratified split + proposal EDA
├── Data/
│   ├── UCI_Credit_Card.csv                     # Full raw dataset (30,000 rows)
│   ├── development_set.csv                     # 80% training/development split (24,000 rows)
│   └── reporting_set.csv                       # 20% held-out reporting set (6,000 rows), used ONLY in the final evaluation
├── NOTEBOOKS/
│   ├── descriptive_analysis.ipynb              # Group: exploratory visualizations + summary statistics
│   ├── logistic_regression_and_svm.ipynb       # Student 1 (Toby): penalized logistic regression + SVM
│   ├── random_forest_and_gradient_boosting.ipynb  # Student 2 (William): Random Forest + Gradient Boosting
│   ├── neural_network.ipynb                    # Student 3 (Magnus): PyTorch neural network
│   └── final_reporting_set_evaluation.ipynb    # Group: model comparison, selection, reporting-set evaluation
└── OUTPUT/
    ├── descriptive_fig1_class_balance.png      # Descriptive analysis figures 1–6
    ├── descriptive_fig2_demographics.png
    ├── descriptive_fig3_repayment_status.png
    ├── descriptive_fig4_limit_age_util.png
    ├── descriptive_fig5_trajectories.png
    ├── descriptive_fig6_correlations.png
    ├── descriptive_table1_summary_statistics.csv
    ├── descriptive_table2_by_class.csv
    ├── descriptive_table3_categorical.csv
    ├── logreg_svm_cv_results.csv               # Student 1 CV results
    ├── logreg_svm_confusion_matrices.png
    ├── logreg_svm_roc_pr_curves.png
    ├── group_cv_model_comparison.csv           # CV results + hyperparameters of all five best models
    ├── eval_fig1_cv_model_comparison.png       # Final evaluation figures 1–3
    ├── eval_fig2_reporting_confusion_matrices.png
    ├── eval_fig3_reporting_roc_pr_calibration.png
    └── eval_reporting_set_metrics.csv          # Reporting-set metrics with 95% bootstrap CIs
```

**Suggested reading order:** `descriptive_analysis.ipynb` → the three individual modeling notebooks → `final_reporting_set_evaluation.ipynb` → `final_report.pdf`.

### Section 3: Group Member Responsibilities

| Group member | Role | Assigned modeling task | Notebook |
| :--- | :--- | :--- | :--- |
| **Toby** | Student 1 | Penalized linear model (Lasso / Ridge / ElasticNet logistic regression) **AND** Support Vector Machine | `NOTEBOOKS/logistic_regression_and_svm.ipynb` |
| **William** | Student 2 | Two ensemble methods: Bagging-type (**Random Forest**) **AND** Boosting-type (**Histogram Gradient Boosting**) | `NOTEBOOKS/random_forest_and_gradient_boosting.ipynb` |
| **Magnus** | Student 3 | **One neural network** implemented and trained in **PyTorch** | `NOTEBOOKS/neural_network.ipynb` |

These assignments match the individual notebooks submitted to Canvas.

## Data Split

The split is generated reproducibly by `prepare_data_and_eda.py`: `sklearn.model_selection.train_test_split` with `test_size = 0.20`, `random_state = 42` and `stratify = default.payment.next.month`. The 22.12% default rate is preserved in both splits.

- **`development_set.csv`** (24,000 rows) is used for the descriptive analysis, preprocessing, model training, hyperparameter tuning and cross-validation.
- **`reporting_set.csv`** (6,000 rows) is used **once**, in `final_reporting_set_evaluation.ipynb`, after the model, its hyperparameters and its decision threshold were fixed.

## Shared Evaluation Protocol & Metrics

All five models were compared on equal terms:

- **Same data and features:** only `Data/development_set.csv`, with the same row-wise cleaning and feature engineering in every notebook.
- **Same folds:** `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.
- **Agreed metrics:** 5-fold CV mean ± SD of
  - **ROC-AUC** (primary selection metric)
  - **PR-AUC** (tie-breaker)
  - **Recall**, **Precision** and **F1** for the default class
  - **Accuracy**

  plus the out-of-fold **confusion matrix**.
- **Selection rule (fixed in advance):** highest mean CV ROC-AUC, with PR-AUC as the tie-breaker.
