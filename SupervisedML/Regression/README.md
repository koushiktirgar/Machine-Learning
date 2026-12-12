Medical Insurance Cost Prediction

1. Problem Statement

The objective of this project is to predict individual medical insurance costs based on personal and demographic information such as age, gender, BMI, number of children, smoking status, and residential region.

Machine Learning regression algorithms are used to understand the relationship between these factors and medical insurance charges and to predict insurance costs accurately.

2. Dataset Description

The project uses the Medical Insurance Dataset ("insurance.csv").

- Original Records: 1,338
- Records After Removing Duplicates: 1,337
- Total Features: 6
- Target Variable: Charges
- Missing Values: 0

Dataset Features

Feature| Description
age| Age of the individual
sex| Gender of the individual
bmi| Body Mass Index
children| Number of children
smoker| Smoking status
region| Residential region
charges| Medical insurance cost (Target)



3. Models Used

Three Machine Learning regression algorithms were implemented and evaluated.

1. Linear Regression

A supervised learning algorithm used to predict continuous numerical values by identifying linear relationships between independent and dependent variables.

2. Lasso Regression

A regularized regression algorithm that uses L1 regularization to reduce less important feature coefficients and help prevent overfitting.

3. Ridge Regression

A regularized regression algorithm that uses L2 regularization to control large coefficients and improve model generalization.

4. Model Performance

The following performance metrics were obtained from the implemented models.

Model| R² Score| MSE| RMSE
Linear Regression| 0.806929| 35,478,020.68| 5,956.34
Lasso Regression| 0.806889| 35,485,364.96| 5,956.96
Ridge Regression| 0.806741| 35,512,474.83| 5,959.23

5. Evaluation

The models were evaluated using three important regression metrics:

- R² Score: Measures how well the model explains the variation in the target variable. A higher score indicates a better fit.
- Mean Squared Error (MSE): Measures the average squared difference between actual and predicted values. A lower value is better.
- Root Mean Squared Error (RMSE): Measures prediction error in the same unit as the target variable. A lower value indicates better prediction performance.

All three models achieved an R² score of approximately 80.7%.

6. Best Model

Linear Regression performed slightly better than Lasso and Ridge Regression.

Reasons:

- Highest R² Score: 0.806929
- Lowest MSE: 35,478,020.68
- Lowest RMSE: 5,956.34

Therefore, Linear Regression was selected as the best-performing model among the three tested algorithms.

7. Conclusion

This project demonstrates how Machine Learning regression algorithms can be used to predict medical insurance costs based on individual characteristics.

Three models were implemented and compared: Linear Regression, Lasso Regression, and Ridge Regression.

Based on the evaluation results, Linear Regression achieved the best performance with an R² score of approximately 80.69%.

Through this project, I gained practical experience in data preprocessing, exploratory data analysis, feature encoding, model training, and regression model evaluation.

The project helped strengthen my understanding of the Machine Learning workflow and predictive analytics.

---

Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Jupyter Notebook



