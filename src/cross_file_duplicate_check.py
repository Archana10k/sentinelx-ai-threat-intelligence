
import pandas as pd
import sqlite3
import tempfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"

files = sorted(DATA_DIR.glob("*_cleaned.csv"))

print("=" * 65)
print("SENTINELX - CROSS-FILE DUPLICATE ANALYSIS")
print("=" * 65)

if len(files) != 8:
    raise ValueError(f"Expected 8 cleaned files, found {len(files)}")

# Verify that all files have the same columns
reference_columns = pd.read_csv(files[0], nrows=0).columns.tolist()

for file in files[1:]:
    columns = pd.read_csv(file, nrows=0).columns.tolist()

    if columns != reference_columns:
        raise ValueError(f"Column mismatch found in {file.name}")

print("\nAll eight files have matching column structures.")

# Temporary disk-based database
with tempfile.TemporaryDirectory() as temp_dir:

    db_path = Path(temp_dir) / "duplicate_check.sqlite"
    connection = sqlite3.connect(db_path)

    connection.execute("""
        CREATE TABLE row_files (
            row_hash TEXT,
            file_name TEXT,
            PRIMARY KEY (row_hash, file_name)
        )
    """)

    for file in files:

        print("\nChecking:", file.name)

        chunks = pd.read_csv(
            file,
            chunksize=50000,
            low_memory=False
        )

        for chunk in chunks:

            chunk.columns = chunk.columns.str.strip()

            hashes = pd.util.hash_pandas_object(
                chunk,
                index=False
            )

            records = [
                (format(int(value), "016x"), file.name)
                for value in hashes
            ]

            connection.executemany(
                "INSERT OR IGNORE INTO row_files VALUES (?, ?)",
                records
            )

        connection.commit()

    # Count unique row signatures found in multiple files
    result = connection.execute("""
        SELECT COUNT(*), SUM(file_count - 1)
        FROM (
            SELECT row_hash, COUNT(*) AS file_count
            FROM row_files
            GROUP BY row_hash
            HAVING COUNT(*) > 1
        )
    """).fetchone()

    print("\n" + "=" * 65)
    print("CROSS-FILE DUPLICATE RESULTS")
    print("=" * 65)

    print("Unique row signatures appearing in multiple files:", result[0] or 0)
    print("Additional file occurrences:", result[1] or 0)

    connection.close()

print("\nCross-file duplicate analysis completed!")
