# Week 2 – Machine Learning Assessment

## Overview

This repository contains my Week 2 Machine Learning training assignments. It covers fundamental machine learning concepts, data preprocessing, classification, regression, clustering, model evaluation, and hyperparameter tuning using Python and Scikit-learn.

## Technologies Used

- Python
- Pandas and NumPy
- Scikit-learn
- XGBoost
- Matplotlib



## Project Structure

```text
Week2_Assessment/
│
├── data/
│   ├── raw/
│   └── processed/
│       └── loan_assessment.csv
│
├── models/
│   └── loan_default_pipeline.joblib
│
├── notebooks/
│
├── reports/
│   ├── decision_tree_accuracy.png
│   ├── kmeans_elbow_silhouette.png
│   └── roc_curves.png
│
├── src/
│   ├── prepare_dataset.py
│   ├── task1_data_splitting.py
│   ├── task2_preprocessing_pipeline.py
│   ├── task3_models.py
│   └── task4_evaluation_tuning.py
│
├── Check_dataset.py
├── .gitignore
└── README.md
```

## Tasks Completed

### Task 1 – Data Splitting and Machine Learning Fundamentals

- Split the dataset into training, validation, and testing sets.
- Applied stratified sampling.
- Compared Decision Tree models with different maximum depths.
- Studied overfitting and underfitting.
- Applied cross-validation using Logistic Regression.
- Demonstrated data leakage.
- Learned the supervised and unsupervised learning workflow.

### Task 2 – Data Preprocessing Pipeline

- Handled missing numerical and categorical values.
- Applied SimpleImputer and KNNImputer.
- Used OneHotEncoder and OrdinalEncoder.
- Applied StandardScaler.
- Created new features using date decomposition, interaction terms, and log transformation.
- Built preprocessing workflows using ColumnTransformer and Pipeline.
- Saved and loaded the trained pipeline using Joblib.

### Task 3 – Classification, Regression and Clustering

- Trained Logistic Regression, Decision Tree, Random Forest, and XGBoost classifiers.
- Compared classification models.
- Evaluated prediction probabilities.
- Extracted feature importances.
- Applied Linear Regression, Ridge Regression, and Lasso Regression.
- Compared regression metrics and coefficients.
- Applied K-Means clustering.
- Used inertia and silhouette scores to study the clusters.

### Task 4 – Model Evaluation and Hyperparameter Tuning

- Evaluated models using accuracy, precision, recall, F1-score, and confusion matrices.
- Compared models using ROC-AUC.
- Performed decision threshold tuning.
- Applied GridSearchCV to Random Forest.
- Applied RandomizedSearchCV to XGBoost.
- Compared regression models against a mean baseline.
- Evaluated the selected model on the final test dataset.

## Dataset

The project uses a processed loan assessment dataset containing 17,725 records and 20 columns.

The target variable is `default`:

- `0` – Fully Paid
- `1` – Charged Off

The dataset is used to explore loan default prediction through classification models.

## Model Results

### Classification – Initial Validation Results

| Model | Accuracy |
|---|---:|
| Logistic Regression | 79.88% |
| Decision Tree | 79.24% |
| Random Forest | 77.89% |
| XGBoost | 80.11% |

### Regression Results

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Linear Regression | 5174.94 | 6552.68 | 0.4222 |
| Mean Baseline | 7054.06 | 8620.60 | Approximately 0 |

### Final XGBoost Test Results

| Metric | Score |
|---|---:|
| Accuracy | 57.58% |
| Precision | 29.25% |
| Recall | 78.13% |
| F1-score | 42.57% |
| ROC-AUC | 71.99% |

The classification dataset is imbalanced. A lower decision threshold improved default detection recall, while increasing false-positive predictions. Therefore, accuracy alone is not sufficient to evaluate the model.

## How to Run

1. Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/week2-machine-learning-assessment.git
```

2. Navigate to the project folder:

```bash
cd week2-machine-learning-assessment
```

3. Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

4. Install the required libraries:

```bash
pip install pandas numpy scikit-learn matplotlib xgboost joblib openpyxl
```

5. Run the tasks:

```bash
python src/prepare_dataset.py
python src/task1_data_splitting.py
python src/task2_preprocessing_pipeline.py
python src/task3_models.py
python src/task4_evaluation_tuning.py
```

Make sure the required input dataset is available in the expected location before running the scripts.

## Key Learnings

- Understanding supervised and unsupervised learning.
- Data cleaning and preprocessing.
- Feature engineering and transformation.
- Building reusable Scikit-learn pipelines.
- Training classification and regression models.
- Understanding model evaluation metrics.
- Handling imbalanced datasets.
- Hyperparameter tuning and cross-validation.
- Evaluating and comparing machine learning models.

## Conclusion

Through these assignments, I gained practical experience in building machine learning workflows, preprocessing datasets, training different models, evaluating performance, and improving models through hyperparameter tuning.
