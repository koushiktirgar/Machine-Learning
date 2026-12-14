# AutoFuel – Vehicle Mileage Prediction

## Project Overview
This project focuses on predicting vehicle fuel efficiency measured in Miles Per Gallon (MPG) using historical automotive specifications. By applying exploratory data analysis, preprocessing techniques, and supervised machine learning regression models, the workflow identifies key physical and technical factors driving fuel consumption and evaluates multiple algorithms to determine the best predictive model.

---

## Dataset Features
The analysis uses the **Auto MPG** dataset, consisting of 398 vehicle records across 9 attributes:

| Feature | Description |
| :--- | :--- |
| `mpg` | Target variable representing fuel efficiency in miles per gallon |
| `cylinders` | Number of engine cylinders (multi-valued discrete) |
| `displacement` | Engine displacement in cubic inches |
| `horsepower` | Engine power output |
| `weight` | Vehicle curb weight in pounds |
| `acceleration` | Time in seconds to accelerate from 0 to 60 mph |
| `model year` | Manufacturing year of the vehicle (e.g., 70 corresponds to 1970) |
| `origin` | Manufacturing region code (1: USA, 2: Europe, 3: Japan) |
| `car name` | Unique vehicle model identifier (dropped prior to modeling) |

---

## Machine Learning Workflow

1. **Data Loading & Inspection:** Loaded the dataset using `pandas` and examined data types, summary statistics, and feature distributions.
2. **Data Cleaning & Preprocessing:**
   - Removed the non-predictive `car name` text column.
   - Converted non-numeric entries (`?`) in `horsepower` to numeric values and handled missing records.
3. **Exploratory Data Analysis (EDA):**
   - Visualized engine cylinder counts and target `mpg` distributions.
   - Generated a correlation heatmap and scatter plots to analyze relationships between `weight`, `displacement`, `horsepower`, `model year`, and `mpg`.
4. **Data Preparation:**
   - Split features (`X`) and target (`y`) into training and testing subsets.
   - Applied `StandardScaler` to normalize numerical features before training linear models.
5. **Model Training & Evaluation:** Trained and evaluated five regression models using R² Score, Mean Absolute Error (MAE), Mean Squared Error (MSE), and Root Mean Squared Error (RMSE).

---

## Model Comparison & Results

| Model | R² Score | MAE | MSE | RMSE |
| :--- | :---: | :---: | :---: | :---: |
| **Random Forest Regressor** | **0.88** | **1.8351** | **6.7393** | **2.5960** |
| **Decision Tree Regressor** | 0.8521 | 2.2350 | 9.3863 | 3.0637 |
| **Linear Regression** | 0.8195 | 2.7088 | 11.4548 | 3.3845 |
| **Ridge Regression** | 0.8192 | 2.7102 | 11.4753 | 3.3875 |
| **Lasso Regression** | 0.8045 | 2.6942 | 12.4034 | 3.5218 |

### Key Findings
- **Best Performing Model:** `RandomForestRegressor` achieved the highest accuracy with an **R² score of 0.88** (explaining approximately 89.4% of the variance in fuel efficiency) and the lowest error metrics (**RMSE of 2.60 MPG** and **MAE of 1.84 MPG**).
- **Non-Linear Relationships:** Ensemble and tree-based models outperformed linear models (`Linear`, `Ridge`, and `Lasso`), demonstrating non-linear interactions between vehicle weight, engine displacement, horsepower, and fuel efficiency.
- **Regularization Behavior:** `Ridge` regression closely matched standard `LinearRegression`, while `Lasso` (with default `alpha=1.0`) showed slight underfitting due to coefficient shrinkage.
