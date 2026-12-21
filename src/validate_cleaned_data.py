
import pandas as pd
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
file_path = PROJECT_ROOT / "data" / "processed" / "monday_cleaned.csv"

print("=" * 60)
print("SENTINELX - CLEANED DATA VALIDATION")
print("=" * 60)

df = pd.read_csv(file_path, low_memory=False)

print("\n1. Dataset shape:")
print(df.shape)

print("\n2. Missing values:")
print(df.isnull().sum().sum())

print("\n3. Duplicate records:")
print(df.duplicated().sum())

print("\n4. Infinite values:")
numeric_df = df.select_dtypes(include=np.number)
print(np.isinf(numeric_df).sum().sum())

print("\n5. Traffic label distribution:")
print(df["Label"].value_counts())

print("\n6. Column names have whitespace:")
print(df.columns[df.columns != df.columns.str.strip()].tolist())

print("\nValidation completed!")
