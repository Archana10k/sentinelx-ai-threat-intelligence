
"""
SentinelX - First scalable ML baseline

Model: SGDClassifier with log-loss
Training uses only group-aware training records.
Imputer and scaler are fitted only on training data.

No full-size split CSV copies are created.
"""

from pathlib import Path
import gc
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    confusion_matrix,
    classification_report
)


ROOT = Path(__file__).resolve().parents[1]

MASTER = ROOT / "data/processed/master_dataset.csv"
ASSIGNMENT = ROOT / "data/group_aware/row_split_assignment.npy"

MODEL_DIR = ROOT / "models/baseline"
REPORT_DIR = ROOT / "reports/models"

CHUNK_SIZE = 50_000
SCALER_SAMPLE_PER_CHUNK = 4_000
EPOCHS = 2
RANDOM_STATE = 42


def prepare_features(frame, feature_columns):

    X = frame[feature_columns].copy()

    for column in feature_columns:
        X[column] = pd.to_numeric(
            X[column],
            errors="coerce"
        )

    X = X.replace([np.inf, -np.inf], np.nan)

    return X


def main():

    print("=" * 70)
    print("SENTINELX - BASELINE MACHINE LEARNING")
    print("=" * 70)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    if not MASTER.exists() or not ASSIGNMENT.exists():
        raise FileNotFoundError("Required dataset or assignment missing.")

    assignments = np.load(ASSIGNMENT, mmap_mode="r")

    header = pd.read_csv(MASTER, nrows=0)

    feature_columns = [
        c for c in header.columns
        if c not in ["Label", "source_file"]
    ]

    print(f"\nFeature count: {len(feature_columns)}")

    # -------------------------------------------------------
    # PASS 1: Class counts and training-only scaler sample
    # -------------------------------------------------------

    print("\n[1/5] Preparing training data and class statistics...")

    class_counts = {}
    scaler_samples = []
    row_position = 0

    rng = np.random.default_rng(RANDOM_STATE)

    for chunk in pd.read_csv(
        MASTER,
        chunksize=CHUNK_SIZE,
        low_memory=False
    ):

        y = (
            chunk["Label"]
            .astype("string")
            .str.strip()
            .fillna("UNKNOWN")
        )

        current = assignments[
            row_position:row_position + len(chunk)
        ]

        row_position += len(chunk)

        train_mask = current == 0

        for label, count in y[train_mask].value_counts().items():
            class_counts[label] = (
                class_counts.get(label, 0) + int(count)
            )

        if train_mask.any():

            train_frame = chunk.loc[train_mask]

            sample_size = min(
                SCALER_SAMPLE_PER_CHUNK,
                len(train_frame)
            )

            sample = train_frame.sample(
                n=sample_size,
                random_state=RANDOM_STATE
            )

            scaler_samples.append(
                prepare_features(sample, feature_columns)
            )

        del chunk, y
        gc.collect()

    if row_position != len(assignments):
        raise ValueError("Dataset and assignment row counts differ.")

    classes = np.array(sorted(class_counts.keys()))

    print(f"Training records: {sum(class_counts.values()):,}")
    print(f"Classes: {len(classes)}")

    if len(classes) < 2:
        raise ValueError("At least two classes are required.")

    scaler_data = pd.concat(
        scaler_samples,
        ignore_index=True
    )

    print(f"Scaler sample: {len(scaler_data):,} rows")

    # -------------------------------------------------------
    # Fit imputer and scaler ONLY on training sample
    # -------------------------------------------------------

    print("\n[2/5] Fitting training-only preprocessing...")

    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    X_sample = imputer.fit_transform(scaler_data)
    scaler.fit(X_sample)

    del scaler_data, scaler_samples, X_sample
    gc.collect()

    # Class weights computed from training labels only.
    total_train = sum(class_counts.values())

    class_weights = {
        label: total_train / (
            len(classes) * class_counts[label]
        )
        for label in classes
    }

    model = SGDClassifier(
        loss="log_loss",
        penalty="l2",
        alpha=0.0001,
        class_weight=class_weights,
        random_state=RANDOM_STATE,
        learning_rate="optimal",
        average=True
    )

    # -------------------------------------------------------
    # PASS 2: Incremental model training
    # -------------------------------------------------------

    print("\n[3/5] Training SGD classifier...")

    for epoch in range(EPOCHS):

        row_position = 0
        trained_rows = 0

        print(f"\nEpoch {epoch + 1}/{EPOCHS}")

        for chunk in pd.read_csv(
            MASTER,
            chunksize=CHUNK_SIZE,
            low_memory=False
        ):

            current = assignments[
                row_position:row_position + len(chunk)
            ]

            row_position += len(chunk)

            mask = current == 0

            if not mask.any():
                continue

            train_frame = chunk.loc[mask]

            X = prepare_features(
                train_frame,
                feature_columns
            )

            y = (
                train_frame["Label"]
                .astype("string")
                .str.strip()
                .fillna("UNKNOWN")
                .to_numpy()
            )

            X = imputer.transform(X)
            X = scaler.transform(X)

            # Shuffle within chunks to reduce source-order bias.
            order = rng.permutation(len(y))
            X = X[order]
            y = y[order]

            if epoch == 0 and trained_rows == 0:
                model.partial_fit(X, y, classes=classes)
            else:
                model.partial_fit(X, y)

            trained_rows += len(y)

            del chunk, train_frame, X, y
            gc.collect()

        print(f"Training records processed: {trained_rows:,}")

    # -------------------------------------------------------
    # PASS 3: Validation and test evaluation
    # -------------------------------------------------------

    print("\n[4/5] Evaluating validation and test splits...")

    split_names = {
        1: "validation",
        2: "test"
    }

    confusion_matrices = {
        name: np.zeros(
            (len(classes), len(classes)),
            dtype=np.int64
        )
        for name in split_names.values()
    }

    row_position = 0

    for chunk in pd.read_csv(
        MASTER,
        chunksize=CHUNK_SIZE,
        low_memory=False
    ):

        current = assignments[
            row_position:row_position + len(chunk)
        ]

        row_position += len(chunk)

        for split_id, split_name in split_names.items():

            mask = current == split_id

            if not mask.any():
                continue

            frame = chunk.loc[mask]

            X = prepare_features(frame, feature_columns)

            y = (
                frame["Label"]
                .astype("string")
                .str.strip()
                .fillna("UNKNOWN")
                .to_numpy()
            )

            X = imputer.transform(X)
            X = scaler.transform(X)

            predictions = model.predict(X)

            confusion_matrices[split_name] += confusion_matrix(
                y,
                predictions,
                labels=classes
            )

        del chunk
        gc.collect()

    # -------------------------------------------------------
    # Save artifacts and evaluation reports
    # -------------------------------------------------------

    print("\n[5/5] Saving model and reports...")

    artifact = {
        "model": model,
        "imputer": imputer,
        "scaler": scaler,
        "feature_columns": feature_columns,
        "classes": classes.tolist()
    }

    model_path = MODEL_DIR / "sgd_baseline.joblib"
    joblib.dump(artifact, model_path, compress=3)

    for split_name, matrix in confusion_matrices.items():

        report = classification_report(
            np.repeat(classes, matrix.sum(axis=1)),
            np.concatenate([
                np.repeat(classes, row.sum())
                for row in matrix
            ]) if matrix.sum() else [],
            labels=classes,
            output_dict=True,
            zero_division=0
        )

        # Calculate metrics directly from the confusion matrix.
        tp = np.diag(matrix).astype(float)
        support = matrix.sum(axis=1).astype(float)
        predicted = matrix.sum(axis=0).astype(float)

        precision = np.divide(
            tp, predicted,
            out=np.zeros_like(tp),
            where=predicted != 0
        )

        recall = np.divide(
            tp, support,
            out=np.zeros_like(tp),
            where=support != 0
        )

        f1 = np.divide(
            2 * precision * recall,
            precision + recall,
            out=np.zeros_like(tp),
            where=(precision + recall) != 0
        )

        rows = []

        for i, label in enumerate(classes):

            rows.append({
                "class": label,
                "precision": precision[i],
                "recall": recall[i],
                "f1_score": f1[i],
                "support": int(support[i])
            })

        rows.append({
            "class": "MACRO_AVERAGE",
            "precision": precision.mean(),
            "recall": recall.mean(),
            "f1_score": f1.mean(),
            "support": int(support.sum())
        })

        accuracy = (
            tp.sum() / matrix.sum()
            if matrix.sum() else 0
        )

        rows.append({
            "class": "OVERALL_ACCURACY",
            "precision": accuracy,
            "recall": accuracy,
            "f1_score": accuracy,
            "support": int(matrix.sum())
        })

        pd.DataFrame(rows).to_csv(
            REPORT_DIR / f"{split_name}_sgd_report.csv",
            index=False
        )

        pd.DataFrame(
            matrix,
            index=classes,
            columns=classes
        ).to_csv(
            REPORT_DIR / f"{split_name}_sgd_confusion_matrix.csv"
        )

        print(
            f"{split_name.capitalize()} accuracy: "
            f"{accuracy:.4f}"
        )

    metadata = {
        "model": "SGDClassifier",
        "loss": "log_loss",
        "epochs": EPOCHS,
        "training_records": total_train,
        "classes": classes.tolist(),
        "preprocessing": "Training-only median imputation and scaling",
        "class_weight": "Balanced from training class frequencies"
    }

    with open(
        MODEL_DIR / "training_metadata.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(metadata, f, indent=4)

    print("\n" + "=" * 70)
    print("BASELINE TRAINING COMPLETED")
    print("=" * 70)
    print(f"Model: {model_path}")
    print(f"Reports: {REPORT_DIR}")


if __name__ == "__main__":
    main()
