
import pandas as pd
import sqlite3
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"

files = sorted(DATA_DIR.glob("*_cleaned.csv"))

print("=" * 65)
print("SENTINELX - VERIFIED LABEL CONFLICT ANALYSIS")
print("=" * 65)

if len(files) != 8:
    raise ValueError(f"Expected 8 files, found {len(files)}")

with tempfile.TemporaryDirectory() as temp_dir:

    db_path = Path(temp_dir) / "verified_analysis.sqlite"
    connection = sqlite3.connect(db_path)

    connection.execute("""
        CREATE TABLE records (
            feature_hash TEXT,
            file_name TEXT,
            label TEXT,
            PRIMARY KEY (feature_hash, file_name, label)
        )
    """)

    for file in files:

        print("\nAnalysing:", file.name)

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

    # Conflicts across all files, including within a file
    all_conflicts = connection.execute("""
        SELECT COUNT(*)
        FROM (
            SELECT feature_hash
            FROM records
            GROUP BY feature_hash
            HAVING COUNT(DISTINCT label) > 1
        )
    """).fetchone()[0]

    # Shared features occurring in multiple files
    shared = connection.execute("""
        SELECT COUNT(*)
        FROM (
            SELECT feature_hash
            FROM records
            GROUP BY feature_hash
            HAVING COUNT(DISTINCT file_name) > 1
        )
    """).fetchone()[0]

    # Shared features with conflicting labels
    shared_conflicts = connection.execute("""
        SELECT COUNT(*)
        FROM (
            SELECT feature_hash
            FROM records
            GROUP BY feature_hash
            HAVING COUNT(DISTINCT file_name) > 1
               AND COUNT(DISTINCT label) > 1
        )
    """).fetchone()[0]

    print("\n" + "=" * 65)
    print("VERIFIED ANALYSIS RESULTS")
    print("=" * 65)

    print("Shared feature fingerprints:", shared)
    print("All feature fingerprints with conflicting labels:", all_conflicts)
    print("Shared features with conflicting labels:", shared_conflicts)

    connection.close()

print("\nVerified analysis completed!")
