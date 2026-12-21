
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"

MASTER_FILE = DATA_DIR / "master_dataset.csv"
LABEL_REPORT = DATA_DIR / "master_label_distribution.csv"
SOURCE_REPORT = DATA_DIR / "master_source_distribution.csv"
MISSING_REPORT = DATA_DIR / "master_missing_values.csv"

CHUNK_SIZE = 100_000

def main():
    print("=" * 70)
    print("SENTINELX - MASTER DATASET BUILDER")
    print("=" * 70)

    files = sorted(DATA_DIR.glob("*_cleaned.csv"))

    if len(files) != 8:
        raise RuntimeError(
            f"Expected 8 cleaned files, found {len(files)}."
        )

    print(f"\nFound {len(files)} cleaned datasets.")

    # Step 1: Check schemas before combining anything.
    expected_columns = None

    for file in files:
        header = pd.read_csv(file, nrows=0)
        columns = header.columns.str.strip().tolist()

        if len(columns) != len(set(columns)):
            raise ValueError(
                f"Duplicate column names found in {file.name}"
            )

        if expected_columns is None:
            expected_columns = columns
        elif columns != expected_columns:
            raise ValueError(
                f"Column mismatch detected in {file.name}."
            )

    if "Label" not in expected_columns:
        raise ValueError("Required 'Label' column is missing.")

    print("Schema validation: PASSED")
    print(f"Number of original features: {len(expected_columns)}")

    # Step 2: Combine files in chunks.
    if MASTER_FILE.exists():
        MASTER_FILE.unlink()

    total_rows = 0
    label_counts = {}
    source_counts = {}
    missing_counts = {column: 0 for column in expected_columns}

    for file_index, file in enumerate(files):
        print(f"\nProcessing: {file.name}")

        file_rows = 0

        for chunk in pd.read_csv(
            file,
            chunksize=CHUNK_SIZE,
            dtype=str
        ):
            chunk.columns = chunk.columns.str.strip()

            # Keep original feature values and labels.
            chunk.insert(0, "source_file", file.name)

            # Collect label counts.
            counts = chunk["Label"].value_counts(dropna=False)

            for label, count in counts.items():
                label_key = str(label)
                label_counts[label_key] = (
                    label_counts.get(label_key, 0) + int(count)
                )

            # Collect missing values.
            for column in expected_columns:
                missing_counts[column] += int(
                    chunk[column].isna().sum()
                )

            rows = len(chunk)
            file_rows += rows
            total_rows += rows

            # Write the first chunk with headers.
            chunk.to_csv(
                MASTER_FILE,
                mode="w" if file_index == 0 and file_rows == rows
                else "a",
                header=(total_rows == rows),
                index=False,
                encoding="utf-8"
            )

        source_counts[file.name] = file_rows
        print(f"Rows processed: {file_rows:,}")

    # Step 3: Save reports.
    label_df = pd.DataFrame(
        list(label_counts.items()),
        columns=["Label", "Record_Count"]
    ).sort_values("Record_Count", ascending=False)

    source_df = pd.DataFrame(
        list(source_counts.items()),
        columns=["Source_File", "Record_Count"]
    )

    missing_df = pd.DataFrame(
        list(missing_counts.items()),
        columns=["Column", "Missing_Count"]
    ).sort_values("Missing_Count", ascending=False)

    label_df.to_csv(LABEL_REPORT, index=False)
    source_df.to_csv(SOURCE_REPORT, index=False)
    missing_df.to_csv(MISSING_REPORT, index=False)

    # Step 4: Final checks.
    expected_rows = sum(source_counts.values())

    if total_rows != expected_rows:
        raise RuntimeError("Final row-count validation failed.")

    if total_rows != 2_574_264:
        print(
            "\nWARNING: Total rows differ from the previous "
            "cleaning report. Check the source files."
        )

    print("\n" + "=" * 70)
    print("MASTER DATASET BUILD COMPLETED")
    print("=" * 70)

    print(f"\nTotal records: {total_rows:,}")
    print(f"Total columns: {len(expected_columns) + 1}")
    print(f"Master dataset: {MASTER_FILE}")
    print(f"Label report: {LABEL_REPORT}")
    print(f"Source report: {SOURCE_REPORT}")
    print(f"Missing values report: {MISSING_REPORT}")

    print("\nTop labels:")
    print(label_df.head(20).to_string(index=False))

    print("\nMissing values:")
    print(missing_df[missing_df["Missing_Count"] > 0].to_string(
        index=False
    ))

    print("\nAll source records preserved. No cross-file rows deleted.")

if __name__ == "__main__":
    main()
