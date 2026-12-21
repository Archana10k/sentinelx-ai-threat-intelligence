
import pandas as pd
from pathlib import Path

# Find the project directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Locate the dataset folder
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "cicids2017"

# Select Monday's network traffic dataset
file_path = DATA_DIR / "Monday-WorkingHours.pcap_ISCX.csv"

print("=" * 50)
print("SENTINELX - DATA INSPECTION")
print("=" * 50)

# Read the first five records
df = pd.read_csv(file_path, nrows=5, low_memory=False)

print("\nFirst five records:")
print(df.head())

print("\nDataset shape:")
print(df.shape)

print("\nColumn names:")
print(df.columns.tolist())

print("\nData types:")
print(df.dtypes)

print("\nInspection completed successfully!")

# ----------------------------------
# DATA QUALITY ANALYSIS
# ----------------------------------

print("\n" + "=" * 50)
print("DATA QUALITY ANALYSIS")
print("=" * 50)

# 1. Check missing values
print("\nMissing values:")
print(df.isnull().sum())

# 2. Check duplicate records
print("\nDuplicate records:")
print(df.duplicated().sum())

# 3. Check attack labels
print("\nAttack label distribution:")
print(df[" Label"].value_counts())

# 4. Check dataset information
print("\nDataset information:")
df.info()
