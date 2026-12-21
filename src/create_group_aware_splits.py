
"""
SentinelX - Efficient Group-Aware Dataset Splitting

Uses deterministic feature fingerprints to keep identical feature rows
in the same split without expensive StratifiedGroupKFold operations.

Split targets:
    Train      : 70%
    Validation : 15%
    Test       : 15%

The original master dataset is never modified.
"""

from pathlib import Path
import gc
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

MASTER_FILE = ROOT / "data" / "processed" / "master_dataset.csv"
OUTPUT_DIR = ROOT / "data" / "group_aware"
REPORT_DIR = ROOT / "reports" / "validation"

CHUNK_SIZE = 50_000

# Fingerprint modulo 100:
# 0-69  = train
# 70-84 = validation
# 85-99 = test


def main():

    print("=" * 70)
    print("SENTINELX - EFFICIENT GROUP-AWARE SPLITTING")
    print("=" * 70)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    if not MASTER_FILE.exists():
        raise FileNotFoundError(
            f"Master dataset not found: {MASTER_FILE}"
        )

    print("\n[1/5] Reading dataset structure...")

    header = pd.read_csv(MASTER_FILE, nrows=0)
    columns = list(header.columns)

    label_column = "Label"

    if label_column not in columns:
        raise ValueError("Label column not found in master dataset.")

    excluded = {"Label", "source_file"}
    feature_columns = [
        column for column in columns
        if column not in excluded
    ]

    total_rows = sum(
        len(chunk)
        for chunk in pd.read_csv(
            MASTER_FILE,
            usecols=["Label"],
            chunksize=CHUNK_SIZE
        )
    )

    print(f"Total records: {total_rows:,}")
    print(f"Feature columns: {len(feature_columns)}")

    assignment_path = OUTPUT_DIR / "row_split_assignment.npy"

    print("\n[2/5] Creating disk-backed split assignments...")

    assignments = np.lib.format.open_memmap(
        assignment_path,
        mode="w+",
        dtype=np.uint8,
        shape=(total_rows,)
    )

    class_counts = {}
    total_processed = 0

    for chunk_number, chunk in enumerate(
        pd.read_csv(
            MASTER_FILE,
            chunksize=CHUNK_SIZE,
            low_memory=False
        ),
        start=1
    ):

        labels = (
            chunk[label_column]
            .astype("string")
            .str.strip()
            .fillna("UNKNOWN")
        )

        features = chunk[feature_columns].copy()

        # Normalize feature values consistently.
        for column in feature_columns:
            features[column] = pd.to_numeric(
                features[column],
                errors="coerce"
            )

        features = features.astype("float64")

        # Make infinities consistent with missing values.
        features = features.replace(
            [np.inf, -np.inf],
            np.nan
        )

        # Identical feature rows receive the same fingerprint.
        fingerprints = pd.util.hash_pandas_object(
            features,
            index=False
        ).to_numpy(dtype=np.uint64)

        buckets = fingerprints % 100

        chunk_assignments = np.where(
            buckets < 70,
            0,
            np.where(buckets < 85, 1, 2)
        ).astype(np.uint8)

        start = total_processed
        end = start + len(chunk)

        assignments[start:end] = chunk_assignments

        for label, split_id in zip(
            labels.to_numpy(),
            chunk_assignments
        ):

            if label not in class_counts:
                class_counts[label] = [0, 0, 0]

            class_counts[label][int(split_id)] += 1

        total_processed = end

        if chunk_number % 5 == 0 or total_processed == total_rows:
            print(
                f"Processed {total_processed:,} / {total_rows:,} rows"
            )

        del chunk, features, fingerprints, buckets
        gc.collect()

    assignments.flush()
    del assignments

    print("\n[3/5] Creating split summary...")

    split_names = {
        0: "train",
        1: "validation",
        2: "test"
    }

    rows = []

    for label, counts in sorted(class_counts.items()):

        total = sum(counts)

        for split_id, count in enumerate(counts):

            rows.append({
                "label": label,
                "split": split_names[split_id],
                "records": count,
                "percentage_of_class": (
                    round(count / total * 100, 3)
                    if total else 0
                )
            })

    summary = pd.DataFrame(rows)

    summary_path = REPORT_DIR / "group_split_summary.csv"
    summary.to_csv(summary_path, index=False)

    print("\n[4/5] Checking split sizes...")

    assignment_check = np.load(
        assignment_path,
        mmap_mode="r"
    )

    split_totals = {
        "train": int(np.count_nonzero(assignment_check == 0)),
        "validation": int(np.count_nonzero(assignment_check == 1)),
        "test": int(np.count_nonzero(assignment_check == 2))
    }

    for name, count in split_totals.items():

        percentage = count / total_rows * 100

        print(
            f"{name.capitalize():12}: "
            f"{count:,} rows ({percentage:.2f}%)"
        )

    print("\n[5/5] Saving metadata...")

    metadata = {
        "total_records": total_rows,
        "feature_columns": len(feature_columns),
        "split_method": "deterministic feature fingerprint",
        "fingerprint": "pandas hash_pandas_object (64-bit)",
        "split_percentages": {
            "train": 70,
            "validation": 15,
            "test": 15
        },
        "split_counts": split_totals,
        "assignment_file": "row_split_assignment.npy",
        "summary_file": "group_split_summary.csv",
        "group_leakage_prevention": (
            "Identical normalized feature rows map to the same "
            "split using a deterministic fingerprint."
        )
    }

    metadata_path = OUTPUT_DIR / "split_metadata.json"

    with open(metadata_path, "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print("\n" + "=" * 70)
    print("GROUP-AWARE SPLITTING COMPLETED")
    print("=" * 70)

    print(f"Assignment: {assignment_path}")
    print(f"Summary:    {summary_path}")
    print(f"Metadata:   {metadata_path}")

    print(
        "\nImportant: Inspect rare-class distribution in the "
        "summary before model training."
    )


if __name__ == "__main__":
    main()
