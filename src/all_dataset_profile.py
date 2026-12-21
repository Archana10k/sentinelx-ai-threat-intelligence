
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "cicids2017"

csv_files = sorted(DATA_DIR.glob("*.csv"))

print("=" * 65)
print("SENTINELX - COMPLETE CICIDS2017 DATASET PROFILE")
print("=" * 65)

if not csv_files:
    print("No CSV files found!")
    raise SystemExit

grand_total = 0
overall_labels = {}
overall_missing = {}

for file_path in csv_files:
    print(f"\nProcessing: {file_path.name}")

    total_rows = 0
    label_counts = {}
    missing_counts = {}

    chunks = pd.read_csv(
        file_path,
        chunksize=100_000,
        low_memory=False
    )

    for chunk in chunks:
        chunk.columns = chunk.columns.str.strip()
        total_rows += len(chunk)

        # Count missing values
        current_missing = chunk.isnull().sum()

        for column, count in current_missing.items():
            missing_counts[column] = (
                missing_counts.get(column, 0) + int(count)
            )

        # Count traffic labels
        current_labels = chunk["Label"].value_counts()

        for label, count in current_labels.items():
            label_counts[label] = (
                label_counts.get(label, 0) + int(count)
            )

    grand_total += total_rows

    print("Total records:", total_rows)
    print("Traffic labels:")

    for label, count in sorted(label_counts.items()):
        print(f"  {label}: {count}")

    missing_found = {
        column: count
        for column, count in missing_counts.items()
        if count > 0
    }

    print("Missing values:", missing_found if missing_found else "None")

    for label, count in label_counts.items():
        overall_labels[label] = (
            overall_labels.get(label, 0) + count
        )

    for column, count in missing_counts.items():
        overall_missing[column] = (
            overall_missing.get(column, 0) + count
        )

print("\n" + "=" * 65)
print("OVERALL DATASET SUMMARY")
print("=" * 65)

print("\nTotal CSV files:", len(csv_files))
print("Total records:", grand_total)

print("\nOverall traffic label distribution:")
for label, count in sorted(overall_labels.items()):
    print(f"{label}: {count}")

print("\nOverall missing values:")
for column, count in sorted(overall_missing.items()):
    if count > 0:
        print(f"{column}: {count}")

print("\nComplete dataset profiling finished!")
