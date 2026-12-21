
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

MASTER = ROOT / "data" / "processed" / "master_dataset.csv"
ASSIGNMENT = ROOT / "data" / "group_aware" / "row_split_assignment.npy"
SUMMARY = ROOT / "reports" / "validation" / "group_split_summary.csv"

CHUNK_SIZE = 50_000

print("=" * 65)
print("SENTINELX - GROUP-AWARE SPLIT VALIDATION")
print("=" * 65)

if not MASTER.exists() or not ASSIGNMENT.exists():
    raise FileNotFoundError("Master dataset or assignment file is missing.")

assignments = np.load(ASSIGNMENT, mmap_mode="r")

total_rows = 0
class_counts = {}
mismatches = 0

print("\nChecking deterministic group assignments...")

for chunk in pd.read_csv(MASTER, chunksize=CHUNK_SIZE, low_memory=False):

    labels = (
        chunk["Label"]
        .astype("string")
        .str.strip()
        .fillna("UNKNOWN")
    )

    features = chunk.drop(
        columns=["Label", "source_file"],
        errors="ignore"
    ).copy()

    for column in features.columns:
        features[column] = pd.to_numeric(
            features[column],
            errors="coerce"
        )

    features = features.astype("float64")
    features = features.replace([np.inf, -np.inf], np.nan)

    fingerprints = pd.util.hash_pandas_object(
        features,
        index=False
    ).to_numpy(dtype=np.uint64)

    expected = np.where(
        fingerprints % 100 < 70,
        0,
        np.where(fingerprints % 100 < 85, 1, 2)
    ).astype(np.uint8)

    actual = assignments[total_rows:total_rows + len(chunk)]

    mismatches += int(np.count_nonzero(expected != actual))

    for label, split_id in zip(labels.to_numpy(), actual):
        if label not in class_counts:
            class_counts[label] = [0, 0, 0]
        class_counts[label][int(split_id)] += 1

    total_rows += len(chunk)

    if total_rows % 250_000 < CHUNK_SIZE:
        print(f"Validated {total_rows:,} records")

print("\nChecking results...")

if total_rows != len(assignments):
    raise ValueError("Assignment count does not match master dataset.")

if mismatches:
    raise ValueError(
        f"Found {mismatches} inconsistent group assignments."
    )

print("Fingerprint assignment consistency: PASSED")
print(f"Total records checked: {total_rows:,}")

names = ["Train", "Validation", "Test"]

print("\nClass coverage:")

missing_classes = []

for label, counts in sorted(class_counts.items()):
    print(
        f"{label:35} "
        f"Train={counts[0]:8,} "
        f"Val={counts[1]:8,} "
        f"Test={counts[2]:8,}"
    )

    for split_name, count in zip(names, counts):
        if count == 0:
            missing_classes.append((label, split_name))

if missing_classes:
    print("\nWARNING: Some classes are missing from a split.")

    for label, split in missing_classes:
        print(f"  {label}: missing from {split}")
else:
    print("\nAll classes are represented in all three splits.")

print("\n" + "=" * 65)
print("GROUP-AWARE VALIDATION FINISHED")
print("=" * 65)
