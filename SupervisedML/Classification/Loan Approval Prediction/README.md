# Loan Approval Prediction

A machine learning classification workflow for predicting `loan_status` on the `loan_data` dataset (**45,000** rows, **14** raw columns, **0** missing values, and **0** duplicate rows). The notebook covers exploratory data analysis, correlation inspection, one-hot categorical encoding, train-test splitting, feature scaling, and a side-by-side comparison of **Logistic Regression**, **Decision Tree**, and **Random Forest**.

## Dataset Overview

- **Records:** 45,000 total (36,000 training rows / 9,000 test rows at an 80/20 split with `random_state=42`)
- **Target Variable:** `loan_status` (`0` = approved/non-default, `1` = default/rejected; approximately **22.22%** positive class rate)
- **Categorical Features (5):** `person_gender`, `person_education`, `person_home_ownership`, `loan_intent`, `previous_loan_defaults_on_file`
- **Numeric Features (8 predictors + target):** `person_age`, `person_income`, `person_emp_exp`, `loan_amnt`, `loan_int_rate`, `loan_percent_income`, `cb_person_cred_hist_length`, `credit_score`

## Workflow Summary

1. **Data Inspection & EDA:** Checked shape, data types, summary statistics, duplicates, and missing values; plotted countplots, income distribution (`histplot` with KDE), and a numeric correlation heatmap.
2. **Preprocessing & Encoding:** Applied `pd.get_dummies(..., drop_first=True, dtype=int)` across the 5 categorical columns (expanding to 22 feature columns after dropping `loan_status`), split data with `train_test_split`, and scaled features using `StandardScaler`.
3. **Model Training:** Trained `LogisticRegression`, `DecisionTreeClassifier`, and `RandomForestClassifier` on the training set and generated predictions on `x_test`.
4. **Evaluation & Comparison:** Compared confusion matrices, accuracy, precision, recall, and F1-score on the held-out test set (`6,990` actual class `0` and `2,010` actual class `1`).

## Test Set Results (`n = 9,000`)

| Model | Accuracy | Precision (Class 1) | Recall (Class 1) | F1-Score (Class 1) | False Positives | False Negatives |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression | 0.8944 | 0.7752 | 0.7428 | 0.7586 | 433 | 517 |
| Decision Tree | 0.9014 | 0.7746 | 0.7881 | 0.7813 | 461 | 426 |
| Random Forest | 0.9293 | 0.9003 | 0.7687 | 0.8293 | 171 | 465 |

## Key Findings & Next Steps

- **Best Overall Model:** `RandomForestClassifier` achieved the highest accuracy (**0.9293**), F1-score on class `1` (**0.8293**), and precision on class `1` (**0.9003**), cutting false positives down to **171**.
- **Recall Trade-Off:** `DecisionTreeClassifier` achieved slightly higher recall on class `1` (**0.7881**, **1,584** true positives vs. **1,545** for Random Forest), but produced **461** false positives.
- **Data Hygiene Improvements:** Summary statistics show extreme values such as `person_age` up to `144.0` and `person_emp_exp` up to `125`, alongside right-skewed income and loan variables. Future iterations can inspect/clean outliers, log-transform skewed continuous features, and apply `StandardScaler` selectively to continuous columns rather than binary dummy indicators.

## Repository Contents

- `Loan Approval Prediction.ipynb` - End-to-end EDA, preprocessing, model training, confusion matrix comparison, and conclusions.

