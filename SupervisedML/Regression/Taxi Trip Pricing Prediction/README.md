# Taxi Trip Pricing Prediction

A machine learning regression project to predict taxi trip prices based on trip distance, duration, passenger count, time of day, day of the week, traffic conditions, weather, and fare rate parameters.

## Dataset Overview

- **File:** `taxi_trip_pricing.csv`
- **Shape:** 1,000 rows, 11 columns
- **Target Variable:** `Trip_Price`
- **Features:**
  - **Numerical:** `Trip_Distance_km`, `Passenger_Count`, `Base_Fare`, `Per_Km_Rate`, `Per_Minute_Rate`, `Trip_Duration_Minutes`
  - **Categorical:** `Time_of_Day` (4 classes), `Day_of_Week` (2 classes), `Traffic_Conditions` (3 classes), `Weather` (3 classes)

## Project Workflow

1. **Data Cleaning & Preprocessing:**
   - Checked for duplicate records (0 duplicates found).
   - Handled missing values (~5% across columns) using median imputation for numerical features and mode imputation for categorical features.
   - Applied one-hot encoding (`pd.get_dummies`) to categorical columns, resulting in 18 input features.
2. **Exploratory Data Analysis (EDA):**
   - Analyzed categorical distributions using count plots.
   - Examined feature correlations via a heatmap and explored the relationship between `Trip_Distance_km`, `Trip_Price`, and `Traffic_Conditions` using scatter plots.
   - Inspected feature distributions and outliers using histograms (with KDE) and boxplots.
3. **Feature Scaling & Train-Test Split:**
   - Split the dataset into 80% training (800 samples) and 20% testing (200 samples) with `random_state=42`.
   - Standardized features using `StandardScaler`.
4. **Model Training & Evaluation:**
   - Trained and evaluated five regression algorithms: Linear Regression, Ridge, Lasso, Decision Tree Regressor, and Random Forest Regressor.

## Model Performance Comparison

| Model | R2 Score | MSE | RMSE | MAE |
| :--- | :---: | :---: | :---: | :---: |
| **Random Forest Regressor** | **0.9319** | **56.55** | **7.52** | **5.39** |
| Decision Tree Regressor | 0.8330 | 138.75 | 11.78 | 8.87 |
| Lasso Regression | 0.7736 | 188.06 | 13.71 | 9.90 |
| Ridge Regression | 0.7693 | 191.67 | 13.84 | 9.78 |
| Linear Regression | 0.7687 | 192.12 | 13.86 | 9.80 |

- **Best Performing Model:** `RandomForestRegressor` achieved the highest accuracy with an $R^2$ score of **0.9319** and the lowest error metrics (**RMSE:** 7.52, **MAE:** 5.39).
- **Key Feature:** `Trip_Distance_km` is the dominant predictor across both linear coefficients and tree-based feature importances (~0.82).
