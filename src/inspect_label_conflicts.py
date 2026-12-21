
import pandas as pd
import sqlite3
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = DATA_DIR

files = sorted(DATA_DIR.glob("*_cleaned.csv"))

print("=" * 65)
print("SENTINELX - LABEL CONFLICT INVESTIGATION")
print("=" * 65)

with tempfile.TemporaryDirectory() as temp_dir:

    connection = sqlite3.connect(
        Path(temp_dir) / "conflicts.sqlite"
    )

    connection.execute("""
        CREATE TABLE records (
            feature_hash TEXT,
            file_name TEXT,
            label TEXT,
            PRIMARY KEY (feature_hash, file_name, label)
        )
    """)

    for file in files:

        print("\nInspecting:", file.name)

        for chunk in pd.read_csv(
            file,
            chunksize=50000,
            dtype=str,
            keep_default_na=False
        ):

            chunk.columns = chunk.columns.str.strip()

            labels = chunk["Label"].str.strip()
            features = chunk.drop(columns=["Label"])

            hashes = pd.util.hash_pandas_object(
                features,
                index=False
            )

            records = [
                (format(int(h), "016x"), file.name, label)
                for h, label in zip(hashes, labels)
            ]

            connection.executemany(
                "INSERT OR IGNORE INTO records VALUES (?, ?, ?)",
                records
            )

        connection.commit()

    query = """
        SELECT
            feature_hash,
            GROUP_CONCAT(DISTINCT label) AS labels,
            GROUP_CONCAT(DISTINCT file_name) AS files,
            COUNT(DISTINCT label) AS label_count,
            COUNT(DISTINCT file_name) AS file_count
        FROM records
        GROUP BY feature_hash
        HAVING COUNT(DISTINCT label) > 1
    """

    conflicts = pd.read_sql_query(query, connection)

    # Save detailed conflict information
    output_path = OUTPUT_DIR / "label_conflict_details.csv"
    conflicts.to_csv(output_path, index=False)

    # Count combinations of conflicting labels
    conflicts["label_combination"] = conflicts["labels"].apply(
        lambda value: " | ".join(sorted(value.split(",")))
    )

    summary = (
        conflicts["label_combination"]
        .value_counts()
        .reset_index()
    )

    summary.columns = ["Label Combination", "Count"]

    print("\nTotal conflicting fingerprints:", len(conflicts))

    print("\nConflicting label combinations:")
    print(summary.to_string(index=False))

    print("\nDetailed report saved to:", output_path)

    connection.close()

print("\nInvestigation completed!")

