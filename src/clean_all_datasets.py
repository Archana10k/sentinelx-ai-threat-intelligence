
import pandas as pd
import numpy as np
from pathlib import Path

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

RAW_DIR = PROJECT_ROOT / "data" / "raw" / "cicids2017"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

# Find all eight CSV files
csv_files = sorted(RAW_DIR.glob("*.csv"))

print("=" * 65)
print("SENTINELX - COMPLETE CICIDS2017 DATA CLEANING PIPELINE")
print("=" * 65)

if not csv_files:
    raise FileNotFoundError("No CSV files found in the raw dataset folder.")

# --------------------------------------------------
# 2. PROCESS EACH DATASET
# --------------------------------------------------

cleaning_reports = []

for file_path in csv_files:

    print("\n" + "-" * 65)
    print("Processing:", file_path.name)

    df = pd.read_csv(file_path, low_memory=False)

    original_rows = len(df)

    # Standardize column names
    df.columns = df.columns.str.strip()

    # Clean label whitespace without changing attack names
    df["Label"] = df["Label"].astype(str).str.strip()

    # Count missing values before replacing infinities
    missing_before = int(df.isnull().sum().sum())

    # Count positive and negative infinite values
    numeric_df = df.select_dtypes(include=np.number)
    infinite_count = int(np.isinf(numeric_df).sum().sum())

    # Replace infinite values with NaN
    df = df.replace([np.inf, -np.inf], np.nan)

    # Remove duplicate rows within this file
    duplicate_count = int(df.duplicated().sum())
    df = df.drop_duplicates()

    # Keep missing values for a later documented decision
    missing_after = int(df.isnull().sum().sum())

    # Traffic label distribution
    label_counts = df["Label"].value_counts()

    print("Original rows:", original_rows)
    print("Duplicate rows removed:", duplicate_count)
    print("Infinite values found:", infinite_count)
    print("Missing values before:", missing_before)
    print("Missing values after:", missing_after)
    print("Cleaned rows:", len(df))

    print("\nTraffic labels:")
    for label, count in label_counts.items():
        print(f"  {label}: {count}")

    # Save cleaned dataset
    output_name = file_path.stem + "_cleaned.csv"
    output_path = PROCESSED_DIR / output_name

    df.to_csv(output_path, index=False)

    print("\nSaved:", output_name)

    # Store report information
    cleaning_reports.append({
        "file_name": file_path.name,
        "original_rows": original_rows,
        "duplicate_rows_removed": duplicate_count,
        "infinite_values_found": infinite_count,
        "missing_values_before": missing_before,
        "missing_values_after": missing_after,
        "cleaned_rows": len(df),
        "unique_labels": df["Label"].nunique()
    })

# --------------------------------------------------
# 3. SAVE CLEANING REPORT
# --------------------------------------------------

report_df = pd.DataFrame(cleaning_reports)

report_path = PROCESSED_DIR / "cleaning_report.csv"

report_df.to_csv(report_path, index=False)

print("\n" + "=" * 65)
print("OVERALL CLEANING SUMMARY")
print("=" * 65)

print("\nTotal files processed:", len(cleaning_reports))
print("Total original rows:", report_df["original_rows"].sum())
print("Total duplicates removed:", report_df["duplicate_rows_removed"].sum())
print("Total cleaned rows:", report_df["cleaned_rows"].sum())
print("Total infinite values found:", report_df["infinite_values_found"].sum())
print("Total missing values remaining:", report_df["missing_values_after"].sum())

print("\nCleaning report saved to:", report_path)
print("\nALL DATASETS PROCESSED SUCCESSFULLY!")
