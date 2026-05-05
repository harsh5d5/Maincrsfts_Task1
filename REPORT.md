# 🏠 California Housing Prediction - Task 1
**Project: Artificial Intelligence & Machine Learning**

---

## 📋 1. Executive Summary
This project focuses on the end-to-end Machine Learning workflow, from data exploration to model deployment. The objective was to build a reliable **Linear Regression** model to predict median house values in California based on eight key demographic and geographic features.

## 🛠️ 2. Methodology & Workflow
The project was executed in a systematic pipeline to ensure data integrity and model performance:

*   **Data Acquisition:** Utilized the official `fetch_california_housing` dataset from Scikit-Learn.
*   **Exploratory Data Analysis (EDA):** Analyzed feature distributions and handled spatial data (Latitude/Longitude).
*   **Preprocessing Pipeline:**
    *   *Imputation:* Filled missing values using the median strategy.
    *   *Scaling:* Standardized features using `StandardScaler` for optimal gradient descent.
    *   *Feature Engineering:* Implemented **Polynomial Features (Degree 2)** to capture non-linear relationships.

## 📊 3. Performance Metrics
By upgrading the standard Linear Regression with polynomial interactions, the model achieved a significant performance boost.

| Metric | Value |
| :--- | :--- |
| **R-squared (Accuracy)** | **64.57%** |
| **Mean Absolute Error (MAE)** | **0.4704** |
| **Root Mean Squared Error (RMSE)** | **0.6725** |

> **Note:** The target values are in units of $100,000. An MAE of 0.47 means the model is off by approximately **$47,040** on average.

## 🚀 4. Technical Innovation
While the base Linear Regression model typically achieves ~57% accuracy on this dataset, this implementation utilized **Polynomial Feature Mapping**. This allowed the linear model to understand complex interactions between variables (like the combined effect of income and location), resulting in a **7.5% increase in total accuracy.**

## 🏁 5. Conclusion
The Task 1 project successfully demonstrates a functional ML pipeline. The final model provides a robust baseline for house price estimation. Future iterations could involve exploring **Ensemble Methods** (like Random Forests) which have shown potential to reach over **80% accuracy** on this same dataset.

---
*Created as part of the Maincrafts AI/ML Internship - Task 1.*
