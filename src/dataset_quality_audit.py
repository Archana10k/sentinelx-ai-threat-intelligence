
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import hashlib

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "reports" / "data_quality"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MASTER_FILE = DATA_DIR / "master_dataset.csv"

CHUNK_SIZE = 50000

print("=" * 70)
print("SENTINELX - DATASET QUALITY AUDIT")
print("=" * 70)

if not MASTER_FILE.exists():
    raise FileNotFoundError(MASTER_FILE)

# --------------------------------------------------
# 1. Dataset structure and label distribution
# --------------------------------------------------

print("\n[1/6] Analyzing dataset structure and labels...")

label_counts = {}
source_counts = {}
missing_counts = {}
total_rows = 0
total_columns = None
duplicate_rows = 0
fingerprint_labels = {}

FEATURES = None

for chunk in pd.read_csv(MASTER_FILE, chunksize=CHUNK_SIZE):

    chunk.columns = chunk.columns.str.strip()

    if total_columns is None:
        total_columns = len(chunk.columns)

    if FEATURES is None:
        FEATURES = [
            c for c in chunk.columns
            if c not in ["Label", "source_file"]
        ]

    total_rows += len(chunk)

    labels = chunk["Label"].astype(str).str.strip()
    for label, count in labels.value_counts().items():
        label_counts[label] = label_counts.get(label, 0) + int(count)

    if "source_file" in chunk.columns:
        for source, count in chunk["source_file"].value_counts().items():
            source_counts[source] = (
                source_counts.get(source, 0) + int(count)
            )

    for col, count in chunk.isna().sum().items():
        missing_counts[col] = (
            missing_counts.get(col, 0) + int(count)
        )

# --------------------------------------------------
# 2. Class imbalance
# --------------------------------------------------

print("\n[2/6] Calculating class imbalance...")

label_df = pd.DataFrame([
    {
        "class": label,
        "count": count,
        "percentage": count / total_rows * 100
    }
    for label, count in label_counts.items()
])

label_df = label_df.sort_values("count", ascending=False)

label_df["imbalance_ratio_vs_largest"] = (
    label_df["count"].max() / label_df["count"]
)

label_df.to_csv(
    OUTPUT_DIR / "class_imbalance_report.csv",
    index=False
)

plt.figure(figsize=(13, 7))
plt.barh(
    label_df["class"],
    label_df["count"]
)
plt.xscale("log")
plt.xlabel("Number of records (log scale)")
plt.ylabel("Traffic class")
plt.title("CICIDS2017 Class Distribution")
plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "class_imbalance.png",
    dpi=200
)
plt.close()

# --------------------------------------------------
# 3. Missing values
# --------------------------------------------------

print("\n[3/6] Analyzing missing values...")

missing_df = pd.DataFrame([
    {
        "feature": col,
        "missing_count": count,
        "missing_percentage": count / total_rows * 100
    }
    for col, count in missing_counts.items()
])

missing_df = missing_df.sort_values(
    "missing_count",
    ascending=False
)

missing_df.to_csv(
    OUTPUT_DIR / "missing_value_report.csv",
    index=False
)

# --------------------------------------------------
# 4. Duplicate and label-conflict audit
# --------------------------------------------------

print("\n[4/6] Auditing duplicate feature fingerprints...")

db_path = OUTPUT_DIR / "fingerprint_audit.sqlite"

import sqlite3

if db_path.exists():
    db_path.unlink()

connection = sqlite3.connect(db_path)

connection.execute("""
    CREATE TABLE fingerprints (
        fingerprint TEXT PRIMARY KEY,
        first_label TEXT NOT NULL,
        occurrences INTEGER NOT NULL,
        conflicting_label_rows INTEGER NOT NULL
    )
""")

for chunk in pd.read_csv(
    MASTER_FILE,
    chunksize=CHUNK_SIZE
):

    chunk.columns = chunk.columns.str.strip()

    features = chunk[FEATURES].copy()

    features = features.replace(
        [np.inf, -np.inf],
        np.nan
    )

    # Normalize numerical values before hashing.
    features = features.round(8).fillna("MISSING")

    labels = chunk["Label"].astype(str).str.strip()

    hashes = pd.util.hash_pandas_object(
        features,
        index=False
    ).astype("uint64")

    records = {}

    for fingerprint, label in zip(hashes, labels):

        key = str(fingerprint)

        if key not in records:
            records[key] = [label, 0, 0]

        records[key][0] = records[key][0]
        records[key][1] += 1

        if label != records[key][0]:
            records[key][2] += 1

    for fingerprint, values in records.items():

        connection.execute("""
            INSERT INTO fingerprints
            VALUES (?, ?, ?, ?)
            ON CONFLICT(fingerprint)
            DO UPDATE SET
                occurrences =
                    occurrences + excluded.occurrences,
                conflicting_label_rows =
                    conflicting_label_rows
                    + excluded.conflicting_label_rows
        """, (
            fingerprint,
            values[0],
            values[1],
            values[2]
        ))

    connection.commit()

duplicate_stats = connection.execute("""
    SELECT
        COUNT(*) AS unique_fingerprints,
        SUM(CASE WHEN occurrences > 1 THEN 1 ELSE 0 END)
            AS repeated_fingerprints,
        SUM(CASE WHEN conflicting_label_rows > 0 THEN 1 ELSE 0 END)
            AS conflicting_fingerprints,
        SUM(occurrences) AS total_occurrences
    FROM fingerprints
""").fetchone()

duplicate_report = pd.DataFrame([{
    "total_rows": total_rows,
    "unique_feature_fingerprints": duplicate_stats[0],
    "repeated_feature_fingerprints": duplicate_stats[1],
    "conflicting_feature_fingerprints": duplicate_stats[2],
    "total_fingerprint_occurrences": duplicate_stats[3]
}])

duplicate_report.to_csv(
    OUTPUT_DIR / "duplicate_analysis.csv",
    index=False
)

conflict_rows = connection.execute("""
    SELECT fingerprint, first_label,
           occurrences, conflicting_label_rows
    FROM fingerprints
    WHERE conflicting_label_rows > 0
    ORDER BY conflicting_label_rows DESC
""").fetchall()

conflict_df = pd.DataFrame(
    conflict_rows,
    columns=[
        "fingerprint",
        "first_label",
        "occurrences",
        "conflicting_label_rows"
    ]
)

conflict_df.to_csv(
    OUTPUT_DIR / "label_conflict_report.csv",
    index=False
)

connection.close()

# --------------------------------------------------
# 5. Rare class analysis
# --------------------------------------------------

print("\n[5/6] Analyzing rare classes...")

rare_df = label_df[
    label_df["count"] < 1000
].copy()

rare_df.to_csv(
    OUTPUT_DIR / "rare_class_report.csv",
    index=False
)

# --------------------------------------------------
# 6. Summary
# --------------------------------------------------

print("\n[6/6] Generating quality summary...")

summary = [
    "SENTINELX DATASET QUALITY AUDIT",
    "=" * 45,
    f"Total records: {total_rows:,}",
    f"Total columns: {total_columns}",
    f"Total traffic classes: {len(label_counts)}",
    f"Total source files: {len(source_counts)}",
    f"Total missing values: {sum(missing_counts.values()):,}",
    f"Unique feature fingerprints: {duplicate_stats[0]:,}",
    f"Repeated feature fingerprints: {duplicate_stats[1]:,}",
    f"Conflicting feature fingerprints: {duplicate_stats[2]:,}",
    f"Rare classes below 1000 rows: {len(rare_df)}",
    "",
    "CLASS DISTRIBUTION:",
    label_df.to_string(index=False),
    "",
    "RARE CLASSES:",
    rare_df.to_string(index=False),
]

(OUTPUT_DIR / "dataset_quality_summary.txt").write_text(
    "\n".join(summary),
    encoding="utf-8"
)

print("\nAUDIT COMPLETED")
print(f"Total records: {total_rows:,}")
print(f"Classes: {len(label_counts)}")
print(f"Repeated fingerprints: {duplicate_stats[1]:,}")
print(f"Conflicting fingerprints: {duplicate_stats[2]:,}")
print(f"Rare classes: {len(rare_df)}")

print(f"\nReports saved to: {OUTPUT_DIR}")

for file in sorted(OUTPUT_DIR.iterdir()):
    if file.is_file() and file.suffix != ".sqlite":
        print(" -", file.name)

