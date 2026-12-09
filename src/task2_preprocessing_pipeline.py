
import os
import numpy as np
import pandas as pd
import joblib

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler
)
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression



# 1. CREATE REQUIRED FOLDERS


os.makedirs("models", exist_ok=True)


# ==========================================
# 2. FEATURE ENGINEERING
# ==========================================

class LoanFeatureEngineer(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        return self

    def transform(self, X):

        X = X.copy()

        # Remove unnecessary whitespace
        for col in X.select_dtypes(include=["object", "str", "string"]).columns:
            X[col] = X[col].str.strip()

        # Convert issue date into datetime
        issue_date = pd.to_datetime(
            X["issue_d"],
            format="%b-%Y",
            errors="coerce"
        )

        # Create date features
        X["issue_year"] = issue_date.dt.year
        X["issue_month"] = issue_date.dt.month

        # Create income-to-loan ratio
        X["income_to_loan"] = (
            X["annual_inc"] / X["loan_amnt"].replace(0, np.nan)
        )

        # Create log-transformed income
        X["log_annual_inc"] = np.log1p(
            X["annual_inc"].clip(lower=0)
        )

        # Remove original date column
        X = X.drop(columns=["issue_d"])

        return X


# ==========================================
#  LOAD DATASET


df = pd.read_csv("data/processed/loan_assessment.csv")

X = df.drop(columns=["default"])
y = df["default"]

print("Original dataset shape:", X.shape)


# ==========================================
# 4. TRAIN AND VALIDATION SPLIT
# ==========================================

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# ==========================================
# 5. DEFINE FEATURE COLUMNS
# ==========================================

numeric_features = [
    "loan_amnt",
    "annual_inc",
    "dti",
    "delinq_2yrs",
    "fico_range_low",
    "fico_range_high",
    "inq_last_6mths",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
    "issue_year",
    "issue_month",
    "income_to_loan",
    "log_annual_inc"
]

categorical_features = [
    "term",
    "home_ownership",
    "verification_status",
    "purpose",
    "application_type"
]

ordinal_features = ["emp_length"]

# Define employment length in correct order
employment_order = [
    "< 1 year",
    "1 year",
    "2 years",
    "3 years",
    "4 years",
    "5 years",
    "6 years",
    "7 years",
    "8 years",
    "9 years",
    "10+ years"
]


# ==========================================
# 6. NUMERICAL PREPROCESSING
# ==========================================

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])


# ==========================================
# 7. CATEGORICAL PREPROCESSING
# ==========================================

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])


# ==========================================
# 8. ORDINAL PREPROCESSING
# ==========================================

ordinal_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OrdinalEncoder(
        categories=[employment_order],
        handle_unknown="use_encoded_value",
        unknown_value=-1
    ))
])


# ==========================================
# 9. COLUMN TRANSFORMER
# ==========================================

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features),
    ("ord", ordinal_transformer, ordinal_features)
])


# ==========================================
# 10. COMPLETE MACHINE LEARNING PIPELINE
# ==========================================

model = Pipeline(steps=[
    ("feature_engineering", LoanFeatureEngineer()),
    ("preprocessor", preprocessor),
    ("classifier",LogisticRegression(
    solver="lbfgs",
    max_iter=5000,
    C=0.1,
    random_state=42
))
])


# ==========================================
# 11. CROSS VALIDATION
# ==========================================

cv_scores = cross_val_score(
    model,
    X_train,
    y_train,
    cv=5,
    scoring="accuracy"
)

print("\nCross Validation Scores:")
print(cv_scores)

print("\nPipeline CV Accuracy:")
print(round(cv_scores.mean(), 4))


# ==========================================
# 12. TRY KNN IMPUTER
# ==========================================

knn_numeric_transformer = Pipeline(steps=[
    ("scaler", StandardScaler()),
    ("imputer", KNNImputer(n_neighbors=5))
])

knn_preprocessor = ColumnTransformer(transformers=[
    ("num", knn_numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features),
    ("ord", ordinal_transformer, ordinal_features)
])

knn_model = Pipeline(steps=[
    ("feature_engineering", LoanFeatureEngineer()),
    ("preprocessor", knn_preprocessor),
    ("classifier", LogisticRegression(
    solver="lbfgs",
    max_iter=5000,
    C=0.1,
    random_state=42
))
])

knn_scores = cross_val_score(
    knn_model,
    X_train,
    y_train,
    cv=5,
    scoring="accuracy"
)

print("\nKNN Imputer CV Accuracy:")
print(round(knn_scores.mean(), 4))


# ==========================================
# 13. TRAIN FINAL PIPELINE
# ==========================================

model.fit(X_train, y_train)

print("\nFinal pipeline trained successfully!")


# ==========================================
# 14. SAVE PIPELINE USING JOBLIB
# ==========================================

joblib.dump(
    model,
    "models/loan_default_pipeline.joblib"
)

print("\nPipeline saved successfully!")


# ==========================================
# 15. LOAD SAVED PIPELINE
# ==========================================

loaded_model = joblib.load(
    "models/loan_default_pipeline.joblib"
)

print("\nSaved pipeline loaded successfully!")


# ==========================================
# 16. PREDICT THREE NEW RAW ROWS
# ==========================================

new_rows = pd.DataFrame([
    {
        "loan_amnt": 10000,
        "annual_inc": 60000,
        "dti": 15.5,
        "delinq_2yrs": 0,
        "fico_range_low": 700,
        "fico_range_high": 704,
        "inq_last_6mths": 1,
        "open_acc": 8,
        "pub_rec": 0,
        "revol_bal": 5000,
        "revol_util": 35.5,
        "total_acc": 20,
        "term": "36 months",
        "emp_length": "5 years",
        "home_ownership": "RENT",
        "verification_status": "Verified",
        "issue_d": "Dec-2011",
        "purpose": "debt_consolidation",
        "application_type": "Individual"
    },
    {
        "loan_amnt": 25000,
        "annual_inc": 35000,
        "dti": 28.5,
        "delinq_2yrs": 2,
        "fico_range_low": 650,
        "fico_range_high": 654,
        "inq_last_6mths": 3,
        "open_acc": 12,
        "pub_rec": 1,
        "revol_bal": 15000,
        "revol_util": 85.5,
        "total_acc": 25,
        "term": "60 months",
        "emp_length": "1 year",
        "home_ownership": "RENT",
        "verification_status": "Not Verified",
        "issue_d": "Jan-2012",
        "purpose": "credit_card",
        "application_type": "Individual"
    },
    {
        "loan_amnt": 15000,
        "annual_inc": 90000,
        "dti": 12.0,
        "delinq_2yrs": 0,
        "fico_range_low": 740,
        "fico_range_high": 744,
        "inq_last_6mths": 0,
        "open_acc": 10,
        "pub_rec": 0,
        "revol_bal": 3000,
        "revol_util": 20.0,
        "total_acc": 30,
        "term": "36 months",
        "emp_length": "10+ years",
        "home_ownership": "MORTGAGE",
        "verification_status": "Source Verified",
        "issue_d": "Feb-2012",
        "purpose": "home_improvement",
        "application_type": "Individual"
    }
])

# Predict using the loaded pipeline
predictions = loaded_model.predict(new_rows)

print("\nPredictions for 3 new rows:")
print(predictions)

print("\n0 = Fully Paid")
print("1 = Charged Off")
