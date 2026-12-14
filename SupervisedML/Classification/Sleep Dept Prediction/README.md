# Sleep Debt Prediction Using Screen Time & Sleep Metrics

A machine learning workflow built in Python to explore sleep habits, pre-bedtime screen behavior, sleep architecture, and next-day fatigue, and to classify accumulated sleep debt across 8,500 records.

## Project Overview

This project analyzes `bedtime_screentime_sleep_debt.csv` (8,500 rows, 18 original columns) to predict four sleep debt states:

| Target Code | Category | Description | Sample Count |
| :--- | :--- | :--- | :--- |
| `0` | Optimal Recovery | Sufficient and restorative sleep | 1,387 |
| `1` | Mild Deficit | Slight sleep shortage | 2,004 |
| `2` | Moderate Debt | Meaningful sleep shortage | 4,462 |
| `3` | Severe Sleep Debt | High level of accumulated sleep shortage | 647 |

## Dataset Features

- **Demographics & Routine:** `user_id` (dropped during preprocessing), `age`, `gender`, `occupation_type`, `chronotype`, `physical_activity_min`, `caffeine_post_5pm_mg`, `morning_alarm_snoozes`
- **Bedtime Screen Habits:** `bedtime_phone_minutes`, `primary_bedtime_app`, `screen_brightness_pct`, `blue_light_filter_active`
- **Sleep & Fatigue Metrics:** `sleep_latency_min`, `total_sleep_hours`, `deep_sleep_pct`, `rem_sleep_pct`, `next_day_fatigue_score`
- **Target Variable:** `sleep_debt_category`

## Workflow Summary

1. **Data Quality & EDA:** Verified 0 duplicate rows and 0 missing values across all 18 columns; inspected target class distribution, numerical histograms (`bedtime_phone_minutes`, `total_sleep_hours`, `caffeine_post_5pm_mg`, `next_day_fatigue_score`), and fatigue scores across bedtime apps and sleep debt categories.
2. **Preprocessing & Encoding:** Dropped `user_id`, applied one-hot encoding (`pd.get_dummies(..., drop_first=True, dtype=int)`) to `gender`, `occupation_type`, `chronotype`, and `primary_bedtime_app` (expanding to 25 input features), and mapped `sleep_debt_category` to integers `0` through `3`.
3. **Train-Test Split:** Split the dataset into 6,800 training rows and 1,700 test rows (`test_size=0.2`, `random_state=42`).
4. **Model Training & Evaluation:** Trained and evaluated `LogisticRegression`, `DecisionTreeClassifier`, and `RandomForestClassifier` on the 1,700-row test set.

## Model Performance (1,700 Test Samples)

| Model | Accuracy | Macro Precision | Macro Recall | Macro F1 | Weighted F1 | Misclassified |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Logistic Regression (`lr_model`) | 0.8453 | 0.8287 | 0.8056 | 0.8158 | 0.8462 | 263 |
| Decision Tree (`dt_model`) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0 |
| Random Forest (`rf_model`) | 0.9988 | 0.9966 | 0.9994 | 0.9980 | 0.9988 | 2 |

## Key Takeaways & Next Steps

- Tree-based models (`DecisionTreeClassifier` and `RandomForestClassifier`) substantially outperform the unscaled baseline `LogisticRegression` model (`n_iter_: [100]`), capturing non-linear patterns and threshold-like relationships across sleep, screen, and fatigue variables.
- Because `dt_model` reaches 1.0000 accuracy with `max_depth=None`, validate generalization with k-fold cross-validation, inspect feature importances, and test depth constraints (`max_depth`) to check for overfitting or strong deterministic rules.
- Scale continuous predictors with `StandardScaler` and increase `max_iter` if you want a properly converged linear baseline.
