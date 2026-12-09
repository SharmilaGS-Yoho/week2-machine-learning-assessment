
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression
import os

os.makedirs("reports", exist_ok=True)

#  Load dataset
df = pd.read_csv("data/processed/loan_assessment.csv")

#  Clean whitespace in text columns
for col in df.select_dtypes(include=["object"]).columns:
    df[col] = df[col].str.strip()

#  Separate features and target
X = df.drop(columns=["default"])
y = df["default"]

#  Identify numerical and categorical columns
numeric_features = X.select_dtypes(include=["number"]).columns
categorical_features = X.select_dtypes(
    include=["object", "category", "string"]
).columns

print("Numerical columns:", list(numeric_features))
print("Categorical columns:", list(categorical_features))

#  Create preprocessing pipelines

# Handle missing numerical values
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

# Handle missing categorical values and encode them
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore"))
])

# Apply different preprocessing to different columns
preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])



#  Split dataset into training, validation and test sets
X_train, X_temp, y_train, y_temp = train_test_split(
    X, y,
    test_size=0.40,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

#  Test different Decision Tree depths
depths = [1, 3, 5, 10, None]

train_accuracies = []
val_accuracies = []

for depth in depths:

    # Combine preprocessing and model
    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", DecisionTreeClassifier(
            max_depth=depth,
            random_state=42
        ))
    ])

    # Train model
    model.fit(X_train, y_train)

    # Training predictions
    train_predictions = model.predict(X_train)

    # Validation predictions
    val_predictions = model.predict(X_val)

    # Calculate accuracy
    train_accuracy = accuracy_score(
        y_train, train_predictions
    )

    val_accuracy = accuracy_score(
        y_val, val_predictions
    )

    train_accuracies.append(train_accuracy)
    val_accuracies.append(val_accuracy)

    print(f"\nMax Depth: {depth}")
    print(f"Training Accuracy: {train_accuracy:.4f}")
    print(f"Validation Accuracy: {val_accuracy:.4f}")

# Plot accuracy comparison
depth_labels = ["1", "3", "5", "10", "None"]

plt.figure(figsize=(10, 6))

plt.plot(
    depth_labels,
    train_accuracies,
    marker="o",
    label="Training Accuracy"
)

plt.plot(
    depth_labels,
    val_accuracies,
    marker="o",
    label="Validation Accuracy"
)

plt.xlabel("Maximum Tree Depth")
plt.ylabel("Accuracy")
plt.title("Decision Tree: Training vs Validation Accuracy")

plt.legend()
plt.grid(True)

plt.savefig("reports/decision_tree_accuracy.png")
plt.show()

print("*********Logistic regression and Cross Validation scores*********************")

#  Create Logistic Regression pipeline
model = Pipeline(steps=[
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
    solver="saga",
    max_iter=10000,
    tol=0.001,
    random_state=42
))
])

cv_scores = cross_val_score(
    model,
    X_train,
    y_train,
    cv=5,
    scoring="accuracy"
)

print("\nCross Validation Scores:")
print(cv_scores)

print("\nAverage CV Accuracy:")
print(cv_scores.mean())

#  Train on complete training data
model.fit(X_train, y_train)

#  Evaluate on validation data
val_predictions = model.predict(X_val)

val_accuracy = accuracy_score(
    y_val,
    val_predictions
)

print("\nValidation Accuracy:")
print(val_accuracy)



print("*********Data Leakage*********************")

# Use numerical columns only for this experiment
X_numeric = X.select_dtypes(include=["number"]).copy()

# Split the numerical dataset
X_train_num, X_temp_num, y_train_num, y_temp_num = train_test_split(
    X_numeric,
    y,
    test_size=0.40,
    random_state=42,
    stratify=y
)

X_val_num, X_test_num, y_val_num, y_test_num = train_test_split(
    X_temp_num,
    y_temp_num,
    test_size=0.50,
    random_state=42,
    stratify=y_temp_num
)

# -----------------------------------------
# APPROACH 1: INCORRECT - DATA LEAKAGE
# -----------------------------------------

# Fit imputer using the COMPLETE dataset
imputer_bad = SimpleImputer(strategy="median")

X_imputed_bad = imputer_bad.fit_transform(X_numeric)

# Fit scaler using the COMPLETE dataset
scaler_bad = StandardScaler()

X_scaled_bad = scaler_bad.fit_transform(X_imputed_bad)

# Split the already-preprocessed dataset
X_train_bad, X_temp_bad, y_train_bad, y_temp_bad = train_test_split(
    X_scaled_bad,
    y,
    test_size=0.40,
    random_state=42,
    stratify=y
)

X_val_bad, X_test_bad, y_val_bad, y_test_bad = train_test_split(
    X_temp_bad,
    y_temp_bad,
    test_size=0.50,
    random_state=42,
    stratify=y_temp_bad
)

# Train model
bad_model = LogisticRegression(max_iter=2000)

bad_model.fit(X_train_bad, y_train_bad)

bad_predictions = bad_model.predict(X_val_bad)

bad_accuracy = accuracy_score(
    y_val_bad,
    bad_predictions
)

# -----------------------------------------
# APPROACH 2: CORRECT - NO DATA LEAKAGE
# -----------------------------------------

# Create preprocessing and model pipeline
good_model = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(max_iter=2000))
])

# Fit only using training data
good_model.fit(X_train_num, y_train_num)

# Predict validation data
good_predictions = good_model.predict(X_val_num)

good_accuracy = accuracy_score(
    y_val_num,
    good_predictions
)

# -----------------------------------------
# COMPARE RESULTS
# -----------------------------------------

print("\nDATA LEAKAGE COMPARISON")

print("\nIncorrect Approach - Preprocessing Before Split")
print("Validation Accuracy:", round(bad_accuracy, 4))

print("\nCorrect Approach - Pipeline")
print("Validation Accuracy:", round(good_accuracy, 4))

print("\nNote: Leakage does not always increase accuracy.")




# 1. Data leakage occurs when information from validation or 
# test data is used during model training or preprocessing.
# 2. In the incorrect approach, StandardScaler is fitted on the entire dataset before splitting,
#  allowing information from validation and test features to influence scaling.
# 3. In the correct approach, we split the dataset first and fit StandardScaler only on the training data.
# 4. We then use the same fitted scaler to transform validation and test data, 
# preventing preprocessing leakage and ensuring a more reliable evaluation.


# Problem                	Learning type
# Spam detection	         Supervised
# Customer segmentation	 Unsupervised
# House price prediction	 Supervised
# Anomaly detection	     Unsupervised

# 7 steps of the ML workflow
# 1. Data Collection
   
#    Collect relevant data from databases, CSV files, APIs or other sources.
# 2. Data Cleaning and Preprocessing
   
#    Handle missing values, duplicates, incorrect data and encode categorical features.
# 3. Exploratory Data Analysis (EDA)
   
#    Understand the dataset using statistics, charts and visualizations.
# 4. Feature Engineering and Selection
   
#    Create useful features and select the important input variables.
# 5. Train the Model
   
#    Split the dataset and train a suitable Machine Learning algorithm using training data.
# 6. Evaluate and Improve the Model
   
#    Measure performance using suitable metrics and tune hyperparameters.
# 7. Deployment and Monitoring
   
#    Deploy the final model for real-world predictions and monitor its performance.
