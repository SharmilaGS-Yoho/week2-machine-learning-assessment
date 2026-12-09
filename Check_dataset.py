
import pandas as pd

file_path = "data/raw/accepted_2007_to_2018Q4.csv.gz"

# Load only required columns and a limited number of rows
selected_columns = [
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

print("Reading dataset...")

df = pd.read_csv(
    file_path,
    compression="gzip",
    usecols=selected_columns,
    nrows=20000,
    low_memory=True
)

print("\nDataset loaded successfully!")

print("\nDataset Shape:", df.shape)

print("\nFirst 5 Records:")
print(df.head())

print("\nLoan Status Distribution:")
print(df["loan_status"].value_counts())

print("\nMissing Values:")
print(
    df.isnull().sum()
    .sort_values(ascending=False)
    .head(15)
)
