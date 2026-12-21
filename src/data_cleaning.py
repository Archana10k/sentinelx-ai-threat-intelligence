
import pandas as pd
import numpy as np
from pathlib import Path

# Project directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Input and output paths
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "cicids2017"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

input_file = DATA_DIR / "Monday-WorkingHours.pcap_ISCX.csv"
output_file = OUTPUT_DIR / "monday_cleaned.csv"

print("=" * 60)
print("SENTINELX - DATA CLEANING")
print("=" * 60)

# Load dataset
df = pd.read_csv(input_file, low_memory=False)

print("\nOriginal dataset shape:", df.shape)

# 1. Standardize column names
df.columns = df.columns.str.strip()

# 2. Clean label text
df["Label"] = df["Label"].astype(str).str.strip()

# 3. Replace infinite values with missing values
df.replace([np.inf, -np.inf], np.nan, inplace=True)

# 4. Remove duplicate records
duplicates = df.duplicated().sum()
df.drop_duplicates(inplace=True)

# 5. Handle missing numerical values
missing_before = df.isnull().sum().sum()

numeric_columns = df.select_dtypes(include=np.number).columns
df[numeric_columns] = df[numeric_columns].fillna(
    df[numeric_columns].median()
)

print("\nDuplicate records removed:", duplicates)
print("Missing values before cleaning:", missing_before)
print("Missing values after cleaning:", df.isnull().sum().sum())

# 6. Save cleaned dataset
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
df.to_csv(output_file, index=False)

print("\nCleaned dataset shape:", df.shape)
print("Saved to:", output_file)
print("\nData cleaning completed successfully!")
