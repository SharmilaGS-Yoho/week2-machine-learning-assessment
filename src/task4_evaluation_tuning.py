
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    roc_auc_score,
    precision_recall_curve,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from sklearn.dummy import DummyRegressor



#  LOAD DATASET

df = pd.read_csv("data/processed/loan_assessment.csv")

print("DATASET SHAPE:", df.shape)

os.makedirs("reports", exist_ok=True)



#  FEATURE ENGINEERING

class LoanFeatureEngineer(BaseEstimator, TransformerMixin):

    def __init__(self, include_income_to_loan=True):
        self.include_income_to_loan = include_income_to_loan

    def fit(self, X, y=None):
        return self

    def transform(self, X):

        X = X.copy()

        # Remove extra spaces from categorical values
        for col in X.select_dtypes(include=["object", "str"]).columns:
            X[col] = X[col].str.strip()

        # Extract year and month from issue date
        if "issue_d" in X.columns:
            issue_date = pd.to_datetime(
                X["issue_d"],
                format="%b-%Y",
                errors="coerce"
            )

            X["issue_year"] = issue_date.dt.year
            X["issue_month"] = issue_date.dt.month
            X = X.drop(columns=["issue_d"])

        # Create income-to-loan ratio for classification only
        if self.include_income_to_loan:
            X["income_to_loan"] = (
                X["annual_inc"] /
                X["loan_amnt"].replace(0, np.nan)
            )

        # Log transformation of annual income
        X["log_annual_inc"] = np.log1p(
            X["annual_inc"].clip(lower=0)
        )

        return X



#  CLASSIFICATION DATA SPLIT


X = df.drop(columns=["default"])
y = df["default"]

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("\nCLASSIFICATION DATA SPLIT")
print("Training:", X_train.shape)
print("Validation:", X_val.shape)
print("Testing:", X_test.shape)


#  CLASSIFICATION PREPROCESSING PIPELINE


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

emp_length_order = [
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

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

ordinal_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OrdinalEncoder(
        categories=[emp_length_order],
        handle_unknown="use_encoded_value",
        unknown_value=-1
    ))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features),
    ("ord", ordinal_transformer, ordinal_features)
])



#  TRAIN CLASSIFICATION MODELS

logistic_model = Pipeline(steps=[
    ("features", LoanFeatureEngineer()),
    ("preprocessor", clone(preprocessor)),
    ("classifier", LogisticRegression(
        max_iter=5000,
        C=0.1,
        random_state=42
    ))
])

tree_model = Pipeline(steps=[
    ("features", LoanFeatureEngineer()),
    ("preprocessor", clone(preprocessor)),
    ("classifier", DecisionTreeClassifier(
        max_depth=5,
        random_state=42
    ))
])

forest_model = Pipeline(steps=[
    ("features", LoanFeatureEngineer()),
    ("preprocessor", clone(preprocessor)),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        n_jobs=1,
        class_weight="balanced"
    ))
])

xgb_model = Pipeline(steps=[
    ("features", LoanFeatureEngineer()),
    ("preprocessor", clone(preprocessor)),
    ("classifier", XGBClassifier(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=3,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=1
    ))
])

print("\nTRAINING CLASSIFICATION MODELS...")

logistic_model.fit(X_train, y_train)
tree_model.fit(X_train, y_train)
forest_model.fit(X_train, y_train)
xgb_model.fit(X_train, y_train)

models = {
    "Logistic Regression": logistic_model,
    "Decision Tree": tree_model,
    "Random Forest": forest_model,
    "XGBoost": xgb_model
}



# EVALUATION OF EVERY CLASSIFIER


print("\nCLASSIFICATION EVALUATION")

for name, model in models.items():

    y_pred = model.predict(X_val)

    print("\n--------------------------------------")
    print(name)
    print("--------------------------------------")

    print("Accuracy:",
          round(accuracy_score(y_val, y_pred), 4))

    print("Precision:",
          round(precision_score(y_val, y_pred, zero_division=0), 4))

    print("Recall:",
          round(recall_score(y_val, y_pred, zero_division=0), 4))

    print("F1 Score:",
          round(f1_score(y_val, y_pred, zero_division=0), 4))

    print("Confusion Matrix:")
    print(confusion_matrix(y_val, y_pred, labels=[0, 1]))

    print("\nClassification Report:")
    print(classification_report(
        y_val,
        y_pred,
        zero_division=0
    ))



#  ROC CURVES FOR THREE MODELS


roc_models = {
    "Logistic Regression": logistic_model,
    "Random Forest": forest_model,
    "XGBoost": xgb_model
}

plt.figure(figsize=(9, 7))

print("\nROC-AUC SCORES")

for name, model in roc_models.items():

    y_probability = model.predict_proba(X_val)[:, 1]

    fpr, tpr, thresholds = roc_curve(
        y_val,
        y_probability
    )

    auc_score = roc_auc_score(
        y_val,
        y_probability
    )

    print(name, "ROC-AUC:", round(auc_score, 4))

    plt.plot(
        fpr,
        tpr,
        label=f"{name} (AUC = {auc_score:.3f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves - Classification Models")
plt.legend()
plt.grid(True)

plt.savefig("reports/roc_curves.png", dpi=300)
plt.show()



#  DECISION THRESHOLD WITH AT LEAST 75% RECALL


print("\nDECISION THRESHOLD ANALYSIS")

# Use the XGBoost model as the initial threshold candidate.
# The final tuned best model will be selected after tuning below.

threshold_model = xgb_model

val_probabilities = threshold_model.predict_proba(X_val)[:, 1]

precisions, recalls, thresholds = precision_recall_curve(
    y_val,
    val_probabilities
)

# Find thresholds where recall is at least 75%
eligible_indices = np.where(recalls[:-1] >= 0.75)[0]

if len(eligible_indices) > 0:

    # Choose the eligible threshold with highest precision
    best_index = eligible_indices[
        np.argmax(precisions[eligible_indices])
    ]

    selected_threshold = thresholds[best_index]

    threshold_predictions = (
        val_probabilities >= selected_threshold
    ).astype(int)

    print("Selected Threshold:", round(selected_threshold, 4))

    print("Precision at Selected Threshold:",
          round(precision_score(
              y_val,
              threshold_predictions,
              zero_division=0
          ), 4))

    print("Recall at Selected Threshold:",
          round(recall_score(
              y_val,
              threshold_predictions,
              zero_division=0
          ), 4))

else:
    selected_threshold = 0.5
    print("No suitable threshold found. Using 0.5.")



#  GRID SEARCH CV - RANDOM FOREST


print("\nRANDOM FOREST GRID SEARCH")

rf_parameter_grid = {
    "classifier__n_estimators": [100, 200],
    "classifier__max_depth": [10, None],
    "classifier__min_samples_leaf": [1, 3]
}

rf_grid_search = GridSearchCV(
    estimator=forest_model,
    param_grid=rf_parameter_grid,
    cv=3,
    scoring="roc_auc",
    n_jobs=-1,
    verbose=1
)

rf_grid_search.fit(X_train, y_train)

best_rf_model = rf_grid_search.best_estimator_

print("\nBest Random Forest Parameters:")
print(rf_grid_search.best_params_)

print("Best Random Forest CV ROC-AUC:",
      round(rf_grid_search.best_score_, 4))



#  RANDOMIZED SEARCH CV - XGBOOST


print("\nXGBOOST RANDOMIZED SEARCH")

xgb_parameter_grid = {
    "classifier__n_estimators": [100, 200, 300],
    "classifier__learning_rate": [0.03, 0.05, 0.1, 0.2],
    "classifier__max_depth": [3, 4, 5, 6],
    "classifier__subsample": [0.7, 0.8, 1.0],
    "classifier__colsample_bytree": [0.7, 0.8, 1.0]
}

xgb_random_search = RandomizedSearchCV(
    estimator=xgb_model,
    param_distributions=xgb_parameter_grid,
    n_iter=15,
    cv=3,
    scoring="roc_auc",
    random_state=42,
    n_jobs=-1,
    verbose=1
)

xgb_random_search.fit(X_train, y_train)

best_xgb_model = xgb_random_search.best_estimator_

print("\nBest XGBoost Parameters:")
print(xgb_random_search.best_params_)

print("Best XGBoost CV ROC-AUC:",
      round(xgb_random_search.best_score_, 4))

#  COMPARE TUNED MODELS ON VALIDATION DATA


print("\nTUNED MODEL VALIDATION COMPARISON")

tuned_models = {
    "Random Forest": best_rf_model,
    "XGBoost": best_xgb_model
}

tuned_results = []

for name, model in tuned_models.items():

    val_pred = model.predict(X_val)
    val_prob = model.predict_proba(X_val)[:, 1]

    tuned_results.append({
        "Model": name,
        "Validation Accuracy": accuracy_score(y_val, val_pred),
        "Validation F1": f1_score(y_val, val_pred, zero_division=0),
        "Validation ROC-AUC": roc_auc_score(y_val, val_prob)
    })

tuned_results_df = pd.DataFrame(tuned_results)

print(tuned_results_df.to_string(index=False))

#  BEST MODEL USING VALIDATION ROC-AUC


all_candidate_models = {
    "Logistic Regression": logistic_model,
    "Decision Tree": tree_model,
    "Random Forest": best_rf_model,
    "XGBoost": best_xgb_model
}

validation_scores = {}

for name, model in all_candidate_models.items():

    probabilities = model.predict_proba(X_val)[:, 1]

    validation_scores[name] = roc_auc_score(
        y_val,
        probabilities
    )

best_model_name = max(
    validation_scores,
    key=validation_scores.get
)

best_model = all_candidate_models[best_model_name]

print("\nBEST MODEL:", best_model_name)
print("Validation ROC-AUC:",
      round(validation_scores[best_model_name], 4))



#  SELECT THRESHOLD FOR THE BEST MODEL


best_val_probabilities = best_model.predict_proba(X_val)[:, 1]

best_precisions, best_recalls, best_thresholds = precision_recall_curve(
    y_val,
    best_val_probabilities
)

eligible_indices = np.where(best_recalls[:-1] >= 0.75)[0]

if len(eligible_indices) > 0:

    best_index = eligible_indices[
        np.argmax(best_precisions[eligible_indices])
    ]

    final_threshold = best_thresholds[best_index]

else:
    final_threshold = 0.5

best_val_predictions = (
    best_val_probabilities >= final_threshold
).astype(int)

print("\nBEST MODEL THRESHOLD RESULTS")
print("Threshold:", round(final_threshold, 4))
print("Precision:", round(precision_score(
    y_val, best_val_predictions, zero_division=0
), 4))
print("Recall:", round(recall_score(
    y_val, best_val_predictions, zero_division=0
), 4))

# . REGRESSION - MODEL VS MEAN BASELINE


print("\nREGRESSION EVALUATION")

# Target: loan amount
# Do not include loan_amnt or default in regression features.

X_reg = df.drop(columns=["loan_amnt", "default"])
y_reg = df["loan_amnt"]

X_reg_train, X_reg_test, y_reg_train, y_reg_test = train_test_split(
    X_reg,
    y_reg,
    test_size=0.20,
    random_state=42
)

regression_numeric_features = [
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
    "log_annual_inc"
]

regression_categorical_features = [
    "term",
    "home_ownership",
    "verification_status",
    "purpose",
    "application_type"
]

regression_preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, regression_numeric_features),
    ("cat", categorical_transformer, regression_categorical_features),
    ("ord", ordinal_transformer, ordinal_features)
])

regression_model = Pipeline(steps=[
    ("features", LoanFeatureEngineer(include_income_to_loan=False)),
    ("preprocessor", clone(regression_preprocessor)),
    ("regressor", LinearRegression())
])

regression_model.fit(
    X_reg_train,
    y_reg_train
)

regression_predictions = regression_model.predict(X_reg_test)

# Mean baseline predicts the training-set mean every time
mean_baseline = DummyRegressor(strategy="mean")

mean_baseline.fit(
    X_reg_train,
    y_reg_train
)

baseline_predictions = mean_baseline.predict(X_reg_test)


def print_regression_metrics(name, actual, predicted):

    mae = mean_absolute_error(actual, predicted)

    rmse = np.sqrt(mean_squared_error(actual, predicted))

    r2 = r2_score(actual, predicted)

    print("\n", name)
    print("MAE:", round(mae, 2))
    print("RMSE:", round(rmse, 2))
    print("R-squared:", round(r2, 4))


print_regression_metrics(
    "LINEAR REGRESSION",
    y_reg_test,
    regression_predictions
)

print_regression_metrics(
    "MEAN BASELINE",
    y_reg_test,
    baseline_predictions
)

# FINAL TEST EVALUATION - ONLY ONE BEST CLASSIFIER


print("\nFINAL TEST EVALUATION")
print("Selected Model:", best_model_name)

# Test data is used only now, after model selection and
# threshold selection using training/validation data.

test_probabilities = best_model.predict_proba(X_test)[:, 1]

test_predictions = (
    test_probabilities >= final_threshold
).astype(int)

print("Test Accuracy:",
      round(accuracy_score(y_test, test_predictions), 4))

print("Test Precision:",
      round(precision_score(y_test, test_predictions, zero_division=0), 4))

print("Test Recall:",
      round(recall_score(y_test, test_predictions, zero_division=0), 4))

print("Test F1 Score:",
      round(f1_score(y_test, test_predictions, zero_division=0), 4))

print("Test ROC-AUC:",
      round(roc_auc_score(y_test, test_probabilities), 4))

print("\nFinal Test Confusion Matrix:")
print(confusion_matrix(y_test, test_predictions, labels=[0, 1]))

print("\nFINAL CLASSIFICATION REPORT:")
print(classification_report(
    y_test,
    test_predictions,
    zero_division=0
))



