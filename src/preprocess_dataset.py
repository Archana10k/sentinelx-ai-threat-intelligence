
import json
import joblib
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "processed"
OUTPUT_DIR = ROOT / "data" / "preprocessed"

MASTER = DATA_DIR / "master_dataset.csv"

CHUNK_SIZE = 100_000
SAMPLE_LIMIT = 200_000
RANDOM_STATE = 42


def main():

    print("=" * 70)
    print("SENTINELX - PREPROCESSING PIPELINE")
    print("=" * 70)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not MASTER.exists():
        raise FileNotFoundError(
            f"Master dataset not found: {MASTER}"
        )

    # --------------------------------------------------
    # STEP 1: LOAD LABELS
    # --------------------------------------------------

    print("\n[1/7] Reading target labels...")

    labels = pd.read_csv(
        MASTER,
        usecols=["Label"],
        dtype={"Label": "string"}
    )["Label"].str.strip()

    if labels.isna().any() or (labels == "").any():
        raise ValueError("Missing or empty labels detected.")

    label_encoder = LabelEncoder()
    encoded_labels = label_encoder.fit_transform(labels)

    label_mapping = {
        str(label): int(code)
        for code, label in enumerate(label_encoder.classes_)
    }

    with open(
        OUTPUT_DIR / "label_mapping.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            label_mapping,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("Total records:", f"{len(labels):,}")
    print("Number of classes:", len(label_encoder.classes_))

    # --------------------------------------------------
    # STEP 2: CREATE STRATIFIED SPLITS
    # --------------------------------------------------

    print("\n[2/7] Creating stratified train/validation/test splits...")

    indices = np.arange(len(labels))

    train_idx, temp_idx = train_test_split(
        indices,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=encoded_labels
    )

    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=encoded_labels[temp_idx]
    )

    print("Training records:", f"{len(train_idx):,}")
    print("Validation records:", f"{len(val_idx):,}")
    print("Testing records:", f"{len(test_idx):,}")

    # --------------------------------------------------
    # STEP 3: GET FEATURE NAMES
    # --------------------------------------------------

    print("\n[3/7] Inspecting feature columns...")

    header = pd.read_csv(MASTER, nrows=0).columns.tolist()

    feature_columns = [
        column for column in header
        if column not in ["Label", "source_file"]
    ]

    # --------------------------------------------------
    # STEP 4: EXTRACT TRAINING SAMPLE EFFICIENTLY
    # --------------------------------------------------

    print("\n[4/7] Extracting training sample in chunks...")

    rng = np.random.default_rng(RANDOM_STATE)

    sample_idx = np.sort(
        rng.choice(
            train_idx,
            size=min(SAMPLE_LIMIT, len(train_idx)),
            replace=False
        )
    )

    sample_parts = []
    global_position = 0
    collected = 0

    for chunk in pd.read_csv(
        MASTER,
        chunksize=CHUNK_SIZE,
        usecols=feature_columns,
        low_memory=False
    ):

        positions = np.arange(
            global_position,
            global_position + len(chunk)
        )

        mask = np.isin(positions, sample_idx)

        if mask.any():
            sample_parts.append(chunk.loc[mask].copy())
            collected += int(mask.sum())

        global_position += len(chunk)

        print(
            f"Sample extraction progress: "
            f"{min(collected, len(sample_idx)):,}/"
            f"{len(sample_idx):,}"
        )

        if collected >= len(sample_idx):
            break

    sample = pd.concat(sample_parts, ignore_index=True)

    if len(sample) != len(sample_idx):
        raise RuntimeError("Training sample extraction failed.")

    sample = sample.apply(pd.to_numeric, errors="coerce")
    sample = sample.replace([np.inf, -np.inf], np.nan)

    # --------------------------------------------------
    # STEP 5: REMOVE UNUSABLE FEATURES
    # --------------------------------------------------

    print("\n[5/7] Identifying constant and unusable features...")

    usable_columns = [
        column
        for column in sample.columns
        if sample[column].notna().any()
        and sample[column].nunique(dropna=True) > 1
    ]

    removed_columns = [
        column
        for column in feature_columns
        if column not in usable_columns
    ]

    if not usable_columns:
        raise ValueError("No usable features found.")

    print("Original features:", len(feature_columns))
    print("Usable features:", len(usable_columns))
    print("Removed features:", len(removed_columns))

    sample = sample[usable_columns]

    # --------------------------------------------------
    # STEP 6: FIT PREPROCESSING ON TRAINING SAMPLE ONLY
    # --------------------------------------------------

    print("\n[6/7] Fitting imputer and scaler...")

    medians = sample.median().fillna(0)

    sample_imputed = sample.fillna(medians)

    scaler = StandardScaler()
    scaler.fit(sample_imputed)

    preprocessing_bundle = {
        "medians": medians,
        "scaler": scaler,
        "feature_columns": usable_columns,
        "label_encoder": label_encoder
    }

    joblib.dump(
        preprocessing_bundle,
        OUTPUT_DIR / "preprocessing_bundle.joblib"
    )

    # --------------------------------------------------
    # STEP 7: PROCESS AND SAVE SPLITS
    # --------------------------------------------------

    print("\n[7/7] Processing complete dataset in chunks...")

    split_indices = {
        "train": set(train_idx.tolist()),
        "validation": set(val_idx.tolist()),
        "test": set(test_idx.tolist())
    }

    output_paths = {
        name: OUTPUT_DIR / f"{name}_dataset.csv"
        for name in split_indices
    }

    for path in output_paths.values():
        if path.exists():
            path.unlink()

    split_counts = {
        name: 0 for name in split_indices
    }

    first_write = {
        name: True for name in split_indices
    }

    global_position = 0

    for chunk_number, chunk in enumerate(
        pd.read_csv(
            MASTER,
            chunksize=CHUNK_SIZE,
            low_memory=False
        ),
        start=1
    ):

        chunk.columns = chunk.columns.str.strip()

        chunk_labels = chunk["Label"].astype("string").str.strip()

        features = chunk[usable_columns].apply(
            pd.to_numeric,
            errors="coerce"
        )

        features = features.replace(
            [np.inf, -np.inf],
            np.nan
        )

        features = features.fillna(medians)

        transformed = scaler.transform(features)

        transformed_df = pd.DataFrame(
            transformed,
            columns=usable_columns
        )

        positions = np.arange(
            global_position,
            global_position + len(chunk)
        )

        for name, selected_indices in split_indices.items():

            mask = np.isin(
                positions,
                list(selected_indices)
            )

            if not mask.any():
                continue

            output = transformed_df.loc[mask].copy()

            output.insert(
                0,
                "target",
                label_encoder.transform(
                    chunk_labels.loc[mask]
                )
            )

            output.to_csv(
                output_paths[name],
                mode="w" if first_write[name] else "a",
                header=first_write[name],
                index=False
            )

            first_write[name] = False
            split_counts[name] += len(output)

        global_position += len(chunk)

        print(
            f"Dataset processing: chunk {chunk_number} | "
            f"{global_position:,}/{len(labels):,} records"
        )

    # --------------------------------------------------
    # VALIDATION AND REPORTS
    # --------------------------------------------------

    expected_counts = {
        "train": len(train_idx),
        "validation": len(val_idx),
        "test": len(test_idx)
    }

    if split_counts != expected_counts:
        raise RuntimeError(
            f"Split validation failed: {split_counts}"
        )

    split_report = pd.DataFrame([
        {
            "Split": name,
            "Records": count,
            "Percentage": round(
                count / len(labels) * 100,
                2
            )
        }
        for name, count in split_counts.items()
    ])

    split_report.to_csv(
        OUTPUT_DIR / "split_report.csv",
        index=False
    )

    pd.DataFrame({
        "Removed_Feature": removed_columns
    }).to_csv(
        OUTPUT_DIR / "removed_features.csv",
        index=False
    )

    print("\n" + "=" * 70)
    print("PREPROCESSING COMPLETED SUCCESSFULLY")
    print("=" * 70)

    print("\nSplit distribution:")
    print(split_report.to_string(index=False))

    print("\nOutput directory:", OUTPUT_DIR)
    print("\nAll split counts validated.")


if __name__ == "__main__":
    main()
