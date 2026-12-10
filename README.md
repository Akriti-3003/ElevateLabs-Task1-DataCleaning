# Elevate Labs AI & ML Internship — Task 1: Data Cleaning & Preprocessing

## Objective
Clean and prepare the raw Titanic dataset (`Titanic-Dataset.csv`) for machine learning models by handling missing values, encoding categorical variables, removing outliers, and standardizing numerical features.

## Tools & Libraries Used
- **Python 3**
- **Pandas & NumPy** (data manipulation and cleaning)
- **Matplotlib & Seaborn** (outlier visualization)
- **Scikit-Learn** (`StandardScaler` for feature scaling)

## Preprocessing Pipeline

```mermaid
flowchart LR
    A[Raw Dataset<br/>891 rows, 12 cols] --> B[Handle Missing Values<br/>Median Age, Mode Embarked, Drop Cabin]
    B --> C[Encode Categories<br/>Binary Sex, One-Hot Embarked]
    C --> D[Outlier Removal<br/>IQR Method on Age & Fare]
    D --> E[Feature Scaling<br/>StandardScaler on Numerical Cols]
    E --> F[Cleaned Dataset<br/>titanic_cleaned.csv<br/>718 rows, 9 cols]