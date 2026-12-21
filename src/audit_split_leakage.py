
import sqlite3
import numpy as np
import pandas as pd

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "preprocessed"
REPORT_DIR = ROOT / "reports" / "validation"

CHUNK_SIZE = 50_000

SPLITS = {
    "train": 1,
    "validation": 2,
    "test": 4,
}


def main():
    print("=" * 70)
    print("SENTINELX - TRAIN / VALIDATION / TEST LEAKAGE AUDIT")
    print("=" * 70)

    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    db_path = REPORT_DIR / "leakage_audit_temp.sqlite"

    if db_path.exists():
        db_path.unlink()

    connection = sqlite3.connect(db_path)

    connection.execute("""
        CREATE TABLE fingerprints (
            fingerprint INTEGER PRIMARY KEY,
            split_mask INTEGER NOT NULL,
            first_target INTEGER NOT NULL,
            label_conflict INTEGER NOT NULL DEFAULT 0
        )
    """)

    try:
        for split_name, split_code in SPLITS.items():

            file_path = DATA_DIR / f"{split_name}_dataset.csv"

            if not file_path.exists():
                raise FileNotFoundError(file_path)

            print(f"\nChecking {split_name.upper()} dataset...")

            total_rows = 0

            for chunk_number, chunk in enumerate(
                pd.read_csv(file_path, chunksize=CHUNK_SIZE),
                start=1
            ):

                targets = chunk["target"].to_numpy(dtype=np.int64)
                features = chunk.drop(columns=["target"])

                hashes = pd.util.hash_pandas_object(
                    features,
                    index=False
                ).to_numpy(dtype=np.uint64).view(np.int64)

                records = [
                    (int(h), split_code, int(y))
                    for h, y in zip(hashes, targets)
                ]

                connection.executemany("""
                    INSERT INTO fingerprints
                        (fingerprint, split_mask, first_target)
                    VALUES (?, ?, ?)

                    ON CONFLICT(fingerprint) DO UPDATE SET
                        split_mask = split_mask | excluded.split_mask,
                        label_conflict = CASE
                            WHEN first_target != excluded.first_target
                            THEN 1
                            ELSE label_conflict
                        END
                """, records)

                connection.commit()

                total_rows += len(chunk)

                print(
                    f"  Processed {total_rows:,} rows"
                )

            print(
                f"{split_name.upper()} complete: "
                f"{total_rows:,} rows"
            )

        print("\nCalculating leakage statistics...")

        queries = {
            "Unique feature fingerprints": """
                SELECT COUNT(*) FROM fingerprints
            """,
            "Fingerprints appearing in multiple splits": """
                SELECT COUNT(*) FROM fingerprints
                WHERE (split_mask & (split_mask - 1)) != 0
            """,
            "Train and validation overlap": """
                SELECT COUNT(*) FROM fingerprints
                WHERE (split_mask & 3) = 3
            """,
            "Train and test overlap": """
                SELECT COUNT(*) FROM fingerprints
                WHERE (split_mask & 5) = 5
            """,
            "Validation and test overlap": """
                SELECT COUNT(*) FROM fingerprints
                WHERE (split_mask & 6) = 6
            """,
            "Fingerprints present in all three splits": """
                SELECT COUNT(*) FROM fingerprints
                WHERE split_mask = 7
            """,
            "Fingerprints with conflicting targets": """
                SELECT COUNT(*) FROM fingerprints
                WHERE label_conflict = 1
            """
        }

        results = []

        for metric, query in queries.items():
            value = connection.execute(query).fetchone()[0]

            results.append({
                "Metric": metric,
                "Count": int(value)
            })

        report = pd.DataFrame(results)

        report.to_csv(
            REPORT_DIR / "split_leakage_audit.csv",
            index=False
        )

        print("\n" + "=" * 70)
        print("LEAKAGE AUDIT RESULTS")
        print("=" * 70)

        print(report.to_string(index=False))

        print("\nReport saved to:")
        print(REPORT_DIR / "split_leakage_audit.csv")

        print("\nAudit completed successfully.")

    finally:
        connection.close()

        if db_path.exists():
            db_path.unlink()


if __name__ == "__main__":
    main()
