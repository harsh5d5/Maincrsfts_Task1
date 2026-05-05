# --- TASK 1: CALIFORNIA HOUSING LINEAR REGRESSION ---
# This script can be copied into a Jupyter Notebook (.ipynb)
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import pandas as pd
import numpy as np
import joblib

# 1. LOAD DATA
print("Loading California Housing dataset...")
housing = fetch_california_housing(as_frame=True)
X, y = housing.data, housing.target

# 2. SPLIT DATA (80% Train, 20% Test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. PREPROCESSING PIPELINE
# Using PolynomialFeatures (degree 2) to boost Linear Regression accuracy to ~64.5%
pipeline = Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('poly', PolynomialFeatures(degree=2, include_bias=False)),
    ('scaler', StandardScaler())
])

# 4. TRAINING
print("Training Linear Regression model...")
X_train_prepared = pipeline.fit_transform(X_train)
model = LinearRegression()
model.fit(X_train_prepared, y_train)

# 5. EVALUATION
X_test_prepared = pipeline.transform(X_test)
preds = model.predict(X_test_prepared)

print("\n--- MODEL PERFORMANCE ---")
print(f"R-squared (Accuracy): {r2_score(y_test, preds):.4f}")
print(f"MAE: {mean_absolute_error(y_test, preds):.4f}")
print(f"RMSE: {np.sqrt(mean_squared_error(y_test, preds)):.4f}")

# 6. SAVE MODELS
# These files will be used by predict_ui.py
joblib.dump(pipeline, 'housing_pipeline.pkl')
joblib.dump(model, 'housing_model.pkl')
print("\nModels saved as 'housing_pipeline.pkl' and 'housing_model.pkl'")
