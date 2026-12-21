
from pathlib import Path
import sqlite3
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / "data" / "processed" / "master_dataset.csv"
REPORT_DIR = ROOT / "reports" / "data_quality"

DB_FILE = REPORT_DIR / "fingerprint_conflict_verification.sqlite"
REPORT_FILE = REPORT_DIR / "verified_label_conflicts.csv"

CHUNK_SIZE = 50_000
ROUND_DECIMALS = 8


def main():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    if not DATA_FILE.exists():
        raise FileNotFoundError(f"Master dataset not found: {DATA_FILE}")

    # Start with a fresh verification database.
    if DB_FILE.exists():
        DB_FILE.unlink()

    connection = sqlite3.connect(DB_FILE)

    connection.execute("""
        CREATE TABLE fingerprint_labels (
            fingerprint TEXT NOT NULL,
            label TEXT NOT NULL,
            occurrences INTEGER NOT NULL,
            PRIMARY KEY (fingerprint, label)
        )
    """)

    connection.execute("""
        CREATE INDEX idx_fingerprint
        ON fingerprint_labels(fingerprint)
    """)

    total_rows = 0
    feature_columns = None

    print("=" * 70)
    print("SENTINELX - VERIFIED CROSS-CHUNK LABEL CONFLICT AUDIT")
    print("=" * 70)

    try:
        for chunk_number, chunk in enumerate(
            pd.read_csv(DATA_FILE, chunksize=CHUNK_SIZE),
            start=1
        ):
            chunk.columns = chunk.columns.str.strip()

            label_column = next(
                (c for c in chunk.columns if c.lower() == "label"),
                None
            )

            if label_column is None:
                raise ValueError("Label column not found in master dataset.")

            if feature_columns is None:
                feature_columns = [
                    c for c in chunk.columns
                    if c.lower() not in ("label", "source_file")
                ]

            labels = chunk[label_column].fillna("UNKNOWN").astype(str).str.strip()

            features = chunk[feature_columns].apply(
                pd.to_numeric, errors="coerce"
            ).round(ROUND_DECIMALS)

            fingerprints = pd.util.hash_pandas_object(
                features, index=False
            ).astype("uint64").astype(str)

            pairs = pd.DataFrame({
                "fingerprint": fingerprints,
                "label": labels
            })

            grouped = (
                pairs.groupby(["fingerprint", "label"], sort=False)
                .size()
                .reset_index(name="occurrences")
            )

            connection.executemany("""
                INSERT INTO fingerprint_labels
                    (fingerprint, label, occurrences)
                VALUES (?, ?, ?)
                ON CONFLICT(fingerprint, label)
                DO UPDATE SET
                    occurrences =
                    occurrences + excluded.occurrences
            """, grouped.itertuples(index=False, name=None))

            connection.commit()

            total_rows += len(chunk)

            print(
                f"Processed chunk {chunk_number}: "
                f"{total_rows:,} rows"
            )

        print("\nCreating verified conflict report...")

        query = """
            SELECT
                fingerprint,
                COUNT(*) AS distinct_labels,
                SUM(occurrences) AS total_occurrences,
                GROUP_CONCAT(
                    label || ' (' || occurrences || ')',
                    ' | '
                ) AS label_details
            FROM fingerprint_labels
            GROUP BY fingerprint
            HAVING COUNT(*) > 1
            ORDER BY total_occurrences DESC
        """

        conflicts = pd.read_sql_query(query, connection)
        conflicts.to_csv(REPORT_FILE, index=False)

        unique_fingerprints = connection.execute(
            "SELECT COUNT(DISTINCT fingerprint) FROM fingerprint_labels"
        ).fetchone()[0]

        repeated_fingerprints = connection.execute("""
            SELECT COUNT(*)
            FROM (
                SELECT fingerprint
                FROM fingerprint_labels
                GROUP BY fingerprint
                HAVING SUM(occurrences) > 1
            )
        """).fetchone()[0]

        print("\n" + "=" * 70)
        print("VERIFICATION RESULTS")
        print("=" * 70)
        print(f"Rows processed: {total_rows:,}")
        print(f"Unique feature fingerprints: {unique_fingerprints:,}")
        print(f"Repeated feature fingerprints: {repeated_fingerprints:,}")
        print(f"Conflicting fingerprints: {len(conflicts):,}")
        print(f"Report saved: {REPORT_FILE}")
        print("\nNo dataset rows have been deleted or modified.")

        if not conflicts.empty:
            print("\nTop conflicting fingerprints:")
            print(conflicts.head(15).to_string(index=False))
        else:
            print("\nNo conflicting fingerprints were detected.")

    finally:
        connection.close()


if __name__ == "__main__":
    main()
