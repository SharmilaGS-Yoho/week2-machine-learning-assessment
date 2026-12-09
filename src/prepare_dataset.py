
import pandas as pd
from pathlib import Path

# Project directory
BASE_DIR = Path(__file__).resolve().parent.parent

input_path = BASE_DIR / "data" / "raw" / "accepted_2007_to_2018Q4.csv.gz"

output_path = BASE_DIR / "data" / "processed" / "loan_assessment.csv"

# Load selected columns
columns = [
    "loan_amnt",
    "loan_status",
    "term",
    "emp_length",
    "home_ownership",
    "annual_inc",
    "verification_status",
    "issue_d",
    "purpose",
    "dti",
    "delinq_2yrs",
    "inq_last_6mths",
    "open_acc",
    "pub_rec",
    "revol_bal",
    "revol_util",
    "total_acc",
    "application_type",
    "fico_range_low",
    "fico_range_high"
]

df = pd.read_csv(
    input_path,
    usecols=columns,
    nrows=20000,
    compression="gzip",
    low_memory=True
)

print("Original shape:", df.shape)

# Keep only completed loans
df = df[
    df["loan_status"].isin(["Fully Paid", "Charged Off"])
].copy()

# Create binary target
df["default"] = df["loan_status"].map({
    "Fully Paid": 0,
    "Charged Off": 1
})

# Remove original status column
df.drop(columns=["loan_status"], inplace=True)

# Create output directory
output_path.parent.mkdir(parents=True, exist_ok=True)

# Save prepared data
df.to_csv(output_path, index=False)

print("\nPrepared dataset successfully!")

print("Final shape:", df.shape)

print("\nDefault distribution:")
print(df["default"].value_counts())

print("\nDefault percentage:")
print(df["default"].value_counts(normalize=True) * 100)

print("\nMissing values:")
print(df.isnull().sum().sort_values(ascending=False).head(10))

print("\nSaved to:", output_path)
