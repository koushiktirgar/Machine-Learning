# Heart Disease Prediction Using Machine Learning

A supervised binary classification project that predicts the presence of heart disease (`target`) from patient clinical parameters using Python and Scikit-learn.

---

## Project Overview

Cardiovascular diseases are among the leading causes of mortality worldwide. Early risk screening using clinical indicators can help identify patients who require further diagnostic evaluation. In this project, we preprocess patient medical records and compare three classification algorithms—**Logistic Regression**, **Decision Tree**, and **Random Forest**—to predict whether a patient has heart disease (`1`) or not (`0`).

---

## Dataset Description

- **File:** `heart.csv`
- **Records:** 1,025 patients
- **Features:** 13 clinical attributes + 1 binary target variable (no missing values)

| Feature | Description |
| :--- | :--- |
| `age` | Age in years |
| `sex` | Biological sex (`1` = male, `0` = female) |
| `cp` | Chest pain type (`0`–`3`) |
| `trestbps` | Resting blood pressure (in mm Hg) |
| `chol` | Serum cholesterol (in mg/dl) |
| `fbs` | Fasting blood sugar > 120 mg/dl (`1` = true, `0` = false) |
| `restecg` | Resting electrocardiographic results (`0`–`2`) |
| `thalach` | Maximum heart rate achieved |
| `exang` | Exercise-induced angina (`1` = yes, `0` = no) |
| `oldpeak` | ST depression induced by exercise relative to rest |
| `slope` | Slope of the peak exercise ST segment (`0`–`2`) |
| `ca` | Number of major vessels colored by fluoroscopy (`0`–`3`) |
| `thal` | Thalassemia status (`0`–`3`) |
| `target` | **Target variable:** `1` = Heart Disease, `0` = No Heart Disease |

---

## Tech Stack

- **Python 3**
- **Pandas & NumPy** — Data loading, exploration, and manipulation
- **Scikit-learn** — Feature scaling (`StandardScaler`), train-test splitting, model training, and evaluation metrics
- **Matplotlib** — Data visualization
- **Jupyter Notebook** — Interactive development environment

---

## Methodology

1. **Exploratory Data Analysis (EDA):** Checked schema, data types, and confirmed zero null values across all 1,025 rows.
2. **Train-Test Split:** Split the dataset into **80% training** (820 samples) and **20% testing** (205 samples) using `random_state=42`.
3. **Feature Scaling:** Applied `StandardScaler` fit strictly on `x_train` and transformed on `x_test` to prevent data leakage.
4. **Model Training & Evaluation:** Trained and evaluated three classifiers using Accuracy, Confusion Matrix, Precision, Recall, and F1-Score.

---

## Model Results

| Model | Test Accuracy | Precision (Class 1) | Recall (Class 1) | F1-Score (Class 1) | False Negatives |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Logistic Regression** | 79.51% | 0.76 | 0.87 | 0.81 | 13 |
| **Decision Tree** | **98.54%** | **1.00** | **0.97** | **0.99** | **3** |
| **Random Forest** | **98.54%** | **1.00** | **0.97** | **0.99** | **3** |

---

## Key Takeaways

- **Tree-Based Models Excel:** Both **Decision Tree** and **Random Forest** achieved **98.54% test accuracy**, outperforming **Logistic Regression** (**79.51%**) by capturing non-linear interactions among clinical features.
- **Reduced False Negatives:** Tree-based models lowered false negatives from **13** to **3** on the test set (`1.00` precision, `0.97` recall for positive heart disease cases).

---
