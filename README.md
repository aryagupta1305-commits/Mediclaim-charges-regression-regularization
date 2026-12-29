# Mediclaim Charges Prediction: Linear, Lasso & Ridge Regression

## Overview
Predicts medical insurance `charges` on `mediclaim.csv` (1,338 rows, 7 initial columns) with feature engineering (`bmi_smoker`), multicollinearity check (VIF), residual diagnostics, and comparison of Linear Regression, Lasso, and Ridge models.

## Tech Stack
- Python, Pandas, NumPy, Seaborn, Statsmodels
- Scikit-learn (`LabelEncoder`, `train_test_split`, `LinearRegression`, `Lasso`, `Ridge`, regression metrics)

## Key Metrics & Results
- **Dataset Split:** 1,338 total records split 80/20 into 1,070 training rows and 268 testing rows across 7 features (`age`, `sex`, `bmi`, `children`, `smoker`, `region`, `bmi_smoker`).
- **Linear Regression (Test):** MAE `2794.98`, MSE `21862141.20`, RMSE `4675.70`, R² `0.8636`.
- **Lasso Regression (Test):** MAE `2794.20`, MSE `21865532.28`, RMSE `4676.06`, R² `0.8636`.
- **Ridge Regression (Test):** MAE `2785.31`, MSE `21937968.21`, RMSE `4683.80`, R² `0.8631` (lowest test MAE `2785.31` and variance `0.029395`)

## How to Run
1. Place `mediclaim.csv` in the project folder.
2. Install dependencies: `pip install pandas numpy seaborn statsmodels scikit-learn jupyter`.
3. Open the notebook in Jupyter Notebook and run all cells.
