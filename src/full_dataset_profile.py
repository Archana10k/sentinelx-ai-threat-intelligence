
import pandas as pd
from pathlib import Path

# Locate project and dataset
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "cicids2017"

file_path = DATA_DIR / "Monday-WorkingHours.pcap_ISCX.csv"

print("=" * 60)
print("SENTINELX - FULL DATASET PROFILE")
print("=" * 60)

# Read the dataset in chunks of 100,000 rows
chunks = pd.read_csv(
    file_path,
    chunksize=100_000,
    low_memory=False
)

total_rows = 0
missing_values = None
label_counts = {}

# Process each chunk
for chunk in chunks:

    # Remove unnecessary spaces from column names
    chunk.columns = chunk.columns.str.strip()

    total_rows += len(chunk)

    # Count missing values
    current_missing = chunk.isnull().sum()

    if missing_values is None:
        missing_values = current_missing
    else:
        missing_values = missing_values.add(
            current_missing, fill_value=0
        )

    # Count normal and attack traffic
    current_labels = chunk["Label"].value_counts()

    for label, count in current_labels.items():
        label_counts[label] = (
            label_counts.get(label, 0) + count
        )

# Display results
print("\nTotal records:", total_rows)

print("\nMissing values:")
print(missing_values[missing_values > 0])

print("\nTraffic label distribution:")
for label, count in sorted(label_counts.items()):
    print(f"{label}: {count}")

print("\nFull dataset profiling completed!")
