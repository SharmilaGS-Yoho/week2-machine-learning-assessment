
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, OrdinalEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.base import clone
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Load dataset
df = pd.read_csv("data/processed/loan_assessment.csv")

X = df.drop(columns=["default"])
y = df["default"]

# Split dataset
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

#  Feature engineering
class LoanFeatureEngineer:
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()

        for col in X.select_dtypes(
            include=["object", "str", "string"]
        ).columns:
            X[col] = X[col].str.strip()

        issue_date = pd.to_datetime(
            X["issue_d"],
            format="%b-%Y",
            errors="coerce"
        )

        X["issue_year"] = issue_date.dt.year
        X["issue_month"] = issue_date.dt.month

        X["income_to_loan"] = (
            X["annual_inc"] /
            X["loan_amnt"].replace(0, np.nan)
        )

        X["log_annual_inc"] = np.log1p(
            X["annual_inc"].clip(lower=0)
        )

        return X.drop(columns=["issue_d"])

class RegressionFeatureEngineer:
    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()

        # Clean categorical values
        for column in X.select_dtypes(
            include=["object", "str"]
        ).columns:
            X[column] = X[column].str.strip()

        # Extract year and month
        issue_date = pd.to_datetime(
            X["issue_d"],
            format="%b-%Y",
            errors="coerce"
        )

        X["issue_year"] = issue_date.dt.year
        X["issue_month"] = issue_date.dt.month

        # Log transformation of annual income
        X["log_annual_inc"] = np.log1p(
            X["annual_inc"].clip(lower=0)
        )

        # Remove original date column
        X = X.drop(columns=["issue_d"])

        return X
# Define columns
numeric_features = [
    "loan_amnt", "annual_inc", "dti",
    "delinq_2yrs", "fico_range_low", "fico_range_high",
    "inq_last_6mths", "open_acc", "pub_rec",
    "revol_bal", "revol_util", "total_acc",
    "issue_year", "issue_month",
    "income_to_loan", "log_annual_inc"
]

categorical_features = [
    "term", "home_ownership",
    "verification_status", "purpose",
    "application_type"
]

ordinal_features = ["emp_length"]

employment_order = [
    "< 1 year", "1 year", "2 years",
    "3 years", "4 years", "5 years",
    "6 years", "7 years", "8 years",
    "9 years", "10+ years"
]

# Preprocessing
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
        categories=[employment_order],
        handle_unknown="use_encoded_value",
        unknown_value=-1
    ))
])

preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features),
    ("ord", ordinal_transformer, ordinal_features)
])

# Regression-specific preprocessing

regression_numeric_features = [
    "annual_inc", "dti",
    "delinq_2yrs", "fico_range_low", "fico_range_high",
    "inq_last_6mths", "open_acc", "pub_rec",
    "revol_bal", "revol_util", "total_acc",
    "issue_year", "issue_month",
    "log_annual_inc"
]

regression_preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, regression_numeric_features),
    ("cat", categorical_transformer, categorical_features),
    ("ord", ordinal_transformer, ordinal_features)
])

# Logistic Regression pipeline
logistic_model = Pipeline(steps=[
    ("feature_engineering", LoanFeatureEngineer()),
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=5000,
        C=0.1,
        random_state=42
    ))
])

#  Decision Tree pipeline
tree_model = Pipeline(steps=[
    ("feature_engineering", LoanFeatureEngineer()),
    ("preprocessor", preprocessor),
    ("classifier", DecisionTreeClassifier(
        max_depth=5,
        random_state=42
    ))
])

# Train and evaluate Logistic Regression
logistic_model.fit(X_train, y_train)

logistic_predictions = logistic_model.predict(X_val)

print("\nLOGISTIC REGRESSION")
print("Validation Accuracy:",
      accuracy_score(y_val, logistic_predictions))

print(classification_report(y_val, logistic_predictions))

# Train and evaluate Decision Tree
tree_model.fit(X_train, y_train)

tree_predictions = tree_model.predict(X_val)

print("\nDECISION TREE")
print("Validation Accuracy:",
      accuracy_score(y_val, tree_predictions))

print(classification_report(y_val, tree_predictions))


#  Random Forest Classifier


forest_model = Pipeline(steps=[
    ("feature_engineering", LoanFeatureEngineer()),
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        oob_score=True,
        bootstrap=True,
        n_jobs=-1
    ))
])

# Train the model
forest_model.fit(X_train, y_train)

# Predict using validation data
forest_predictions = forest_model.predict(X_val)

# Evaluate the model
print("\nRANDOM FOREST")
print("Validation Accuracy:", accuracy_score(y_val, forest_predictions))

# Print OOB score
print("OOB Score:", forest_model.named_steps["classifier"].oob_score_)


#  Top 5 Important Features


feature_names = forest_model.named_steps["preprocessor"].get_feature_names_out()

importances = forest_model.named_steps["classifier"].feature_importances_

forest_importance = pd.Series(
    importances,
    index=feature_names
).sort_values(ascending=False)

print("\nTOP 5 RANDOM FOREST FEATURES")
print(forest_importance.head(5))


# XGBoost Classifier


# Prepare validation data for XGBoost early stopping
xgb_feature_engineer = LoanFeatureEngineer()

X_train_xgb = xgb_feature_engineer.fit(X_train).transform(X_train)
X_val_xgb = xgb_feature_engineer.transform(X_val)

xgb_eval_preprocessor = clone(preprocessor)

X_train_xgb = xgb_eval_preprocessor.fit_transform(X_train_xgb, y_train)
X_val_xgb = xgb_eval_preprocessor.transform(X_val_xgb)


# Create XGBoost pipeline
xgb_model = Pipeline(steps=[
    ("feature_engineering", LoanFeatureEngineer()),
    ("preprocessor", clone(preprocessor)),
    ("classifier", XGBClassifier(
        n_estimators=1000,
        learning_rate=0.05,
        max_depth=3,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        early_stopping_rounds=20,
        random_state=42,
        n_jobs=-1
    ))
])

# Train with validation data for early stopping
xgb_model.fit(
    X_train,
    y_train,
    classifier__eval_set=[(X_val_xgb, y_val)],
    classifier__verbose=False
)

# Predict on validation data
xgb_predictions = xgb_model.predict(X_val)

# Evaluate model
print("\nXGBOOST CLASSIFIER")
print("Validation Accuracy:", accuracy_score(y_val, xgb_predictions))

# Print best iteration
print(
    "Best Iteration:",
    xgb_model.named_steps["classifier"].best_iteration
)


#  XGBoost Feature Importance

xgb_feature_names = (
    xgb_model.named_steps["preprocessor"].get_feature_names_out()
)

xgb_importances = (
    xgb_model.named_steps["classifier"].feature_importances_
)

xgb_importance = pd.Series(
    xgb_importances,
    index=xgb_feature_names
).sort_values(ascending=False)

print("\nTOP 5 XGBOOST FEATURES")
print(xgb_importance.head(5))


#  Predict Probabilities


# Select first 5 validation rows
X_sample = X_val.iloc[:5]

# Predict classes
predicted_classes = logistic_model.predict(X_sample)

# Predict probabilities
predicted_probabilities = logistic_model.predict_proba(X_sample)

# Compare predictions and probabilities
probability_results = pd.DataFrame({
    "Actual": y_val.iloc[:5].values,
    "Predicted": predicted_classes,
    "Probability_Fully_Paid": predicted_probabilities[:, 0],
    "Probability_Charged_Off": predicted_probabilities[:, 1]
})

print("\nLOGISTIC REGRESSION: PREDICT VS PREDICT_PROBA")
print(probability_results)




#  Regression Models


# Target: loan amount
y_reg = df["loan_amnt"]

# Remove both target columns from input
X_reg = df.drop(columns=["loan_amnt", "default"])

# Train-test split
X_reg_train, X_reg_test, y_reg_train, y_reg_test = train_test_split(
    X_reg,
    y_reg,
    test_size=0.20,
    random_state=42
)

# Create regression models
regression_models = {
    "Linear Regression": LinearRegression(),
    "Ridge Regression": Ridge(alpha=1.0),
    "Lasso Regression": Lasso(alpha=0.1, max_iter=10000)
}

regression_results = {}

for name, model in regression_models.items():

    regression_pipeline = Pipeline(steps=[
        ("feature_engineering", RegressionFeatureEngineer()),
        ("preprocessor", clone(regression_preprocessor)),
        ("regressor", model)
    ])

    # Train model
    regression_pipeline.fit(X_reg_train, y_reg_train)

    # Predict loan amount
    predictions = regression_pipeline.predict(X_reg_test)

    # Evaluate model
    mae = mean_absolute_error(y_reg_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_reg_test, predictions))
    r2 = r2_score(y_reg_test, predictions)

    regression_results[name] = {
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    }

    print(f"\n{name}")
    print("MAE:", mae)
    print("RMSE:", rmse)
    print("R2 Score:", r2)

    # Save fitted pipeline
    regression_models[name] = regression_pipeline



# 9. Compare Coefficients


linear_coefficients = regression_models[
    "Linear Regression"
].named_steps["regressor"].coef_

ridge_coefficients = regression_models[
    "Ridge Regression"
].named_steps["regressor"].coef_

lasso_coefficients = regression_models[
    "Lasso Regression"
].named_steps["regressor"].coef_

# Get transformed feature names
regression_feature_names = regression_models[
    "Linear Regression"
].named_steps["preprocessor"].get_feature_names_out()

coefficient_comparison = pd.DataFrame({
    "Feature": regression_feature_names,
    "Linear": linear_coefficients,
    "Ridge": ridge_coefficients,
    "Lasso": lasso_coefficients
})

print("\nCOEFFICIENT COMPARISON")
print(coefficient_comparison.head(10))

# Count zero coefficients in Lasso
zero_coefficients = np.sum(lasso_coefficients == 0)

print("\nLASSO ZERO COEFFICIENTS:", zero_coefficients)



# K-Means Clustering

# Select 3 numerical features
cluster_data = df[
    ["annual_inc", "dti", "revol_util"]
].copy()

# Reduce annual income skewness
cluster_data["annual_inc"] = np.log1p(
    cluster_data["annual_inc"].clip(lower=0)
)

# Handle missing values
cluster_imputer = SimpleImputer(strategy="median")
cluster_data_imputed = cluster_imputer.fit_transform(cluster_data)

# Scale the features
cluster_scaler = StandardScaler()
cluster_scaled = cluster_scaler.fit_transform(cluster_data_imputed)

# Test K values from 2 to 8
inertia_values = []
silhouette_values = []
k_values = range(2, 9)

for k in k_values:

    kmeans = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    cluster_labels = kmeans.fit_predict(cluster_scaled)

    # Store inertia
    inertia_values.append(kmeans.inertia_)

    # Calculate silhouette score using a sample
    score = silhouette_score(
        cluster_scaled,
        cluster_labels,
        sample_size=5000,
        random_state=42
    )

    silhouette_values.append(score)

    print(f"K = {k}, Silhouette Score = {score:.4f}")



#  Plot Elbow and Silhouette

plt.figure(figsize=(12, 5))

# Elbow plot
plt.subplot(1, 2, 1)
plt.plot(k_values, inertia_values, marker="o")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")
plt.title("K-Means Elbow Method")
plt.xticks(list(k_values))
plt.grid(True)

# Silhouette plot
plt.subplot(1, 2, 2)
plt.plot(k_values, silhouette_values, marker="o")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Silhouette Score")
plt.title("Silhouette Score Comparison")
plt.xticks(list(k_values))
plt.grid(True)

plt.tight_layout()
plt.savefig("reports/kmeans_elbow_silhouette.png")
plt.show()



#  Select Best K

best_k = list(k_values)[
    np.argmax(silhouette_values)
]

print("\nBEST NUMBER OF CLUSTERS:", best_k)

# Train final K-Means model
final_kmeans = KMeans(
    n_clusters=best_k,
    random_state=42,
    n_init=10
)

final_labels = final_kmeans.fit_predict(cluster_scaled)

# Add cluster labels to original data for interpretation
cluster_results = df[
    ["annual_inc", "dti", "revol_util"]
].copy()

cluster_results["cluster"] = final_labels

print("\nCUSTOMER SEGMENT PROFILES")

print(
    cluster_results.groupby("cluster")[
        ["annual_inc", "dti", "revol_util"]
    ].mean().round(2)
)

print("\nCUSTOMER COUNT PER CLUSTER")
print(cluster_results["cluster"].value_counts().sort_index())



#  Model Validation Results Table

results = pd.DataFrame({
    "Model": [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "XGBoost"
    ],
    "Validation Score": [
        accuracy_score(y_val, logistic_model.predict(X_val)),
        accuracy_score(y_val, tree_model.predict(X_val)),
        accuracy_score(y_val, forest_model.predict(X_val)),
        accuracy_score(y_val, xgb_model.named_steps["classifier"].predict(X_val_xgb))
    ]
})

results["Validation Score"] = (
    results["Validation Score"] * 100
).round(2).astype(str) + "%"

print("\nMODEL VALIDATION RESULTS")
print(results.to_string(index=False))


