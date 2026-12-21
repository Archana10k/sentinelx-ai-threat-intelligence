
from pathlib import Path
import gc
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

warnings.filterwarnings("ignore", category=FutureWarning)

ROOT = Path(__file__).resolve().parents[1]

MASTER_FILE = ROOT / "data" / "processed" / "master_dataset.csv"
ASSIGNMENT_FILE = ROOT / "data" / "group_aware" / "row_split_assignment.npy"

MODEL_DIR = ROOT / "data" / "models"
REPORT_DIR = ROOT / "reports" / "models"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 50_000
RANDOM_STATE = 42

# Controlled class-aware sampling for 16 GB RAM.
PER_CHUNK_CLASS_SAMPLE = 300
BENIGN_LIMIT = 20_000
OTHER_CLASS_LIMIT = 7_000

print("=" * 70)
print("SENTINELX - ADVANCED BOOSTING MODELS")
print("=" * 70)

if not MASTER_FILE.exists():
    raise FileNotFoundError(MASTER_FILE)

if not ASSIGNMENT_FILE.exists():
    raise FileNotFoundError(ASSIGNMENT_FILE)

assignments = np.load(ASSIGNMENT_FILE, mmap_mode="r")

# ---------------------------------------------------------
# STEP 1: BUILD TRAINING SAMPLE
# ---------------------------------------------------------

print("\nStep 1: Creating class-aware training sample...")

candidate_parts = []
feature_columns = None
row_position = 0

for chunk_number, chunk in enumerate(
    pd.read_csv(MASTER_FILE, chunksize=CHUNK_SIZE),
    start=1,
):
    chunk_end = row_position + len(chunk)

    if chunk_end > len(assignments):
        raise ValueError("Dataset and split assignment row counts differ.")

    chunk_assignments = np.asarray(
        assignments[row_position:chunk_end]
    )

    if feature_columns is None:
        if "Label" not in chunk.columns:
            raise ValueError("Label column missing.")

        feature_columns = [
            col for col in chunk.columns
            if col not in ("Label", "source_file")
        ]

    train_chunk = chunk.loc[
        chunk_assignments == 0
    ].copy()

    if not train_chunk.empty:

        for col in feature_columns:
            train_chunk[col] = pd.to_numeric(
                train_chunk[col], errors="coerce"
            )

        train_chunk.replace(
            [np.inf, -np.inf],
            np.nan,
            inplace=True,
        )

        for label, group in train_chunk.groupby(
            "Label", sort=False
        ):
            sampled = group.sample(
                n=min(PER_CHUNK_CLASS_SAMPLE, len(group)),
                random_state=RANDOM_STATE + chunk_number,
            )

            candidate_parts.append(
                sampled[feature_columns + ["Label"]]
            )

    row_position = chunk_end

    if chunk_number % 10 == 0:
        print(f"Processed {row_position:,} rows...")

if row_position != len(assignments):
    raise ValueError("Final dataset and assignment counts do not match.")

if not candidate_parts:
    raise ValueError("No training samples collected.")

candidates = pd.concat(candidate_parts, ignore_index=True)

del candidate_parts
gc.collect()

print(f"\nCandidate rows: {len(candidates):,}")

balanced_parts = []

for label, group in candidates.groupby("Label", sort=False):

    limit = (
        BENIGN_LIMIT
        if str(label).strip() == "BENIGN"
        else OTHER_CLASS_LIMIT
    )

    balanced_parts.append(
        group.sample(
            n=min(limit, len(group)),
            random_state=RANDOM_STATE,
        )
    )

train_sample = pd.concat(
    balanced_parts,
    ignore_index=True,
)

train_sample = train_sample.sample(
    frac=1,
    random_state=RANDOM_STATE,
).reset_index(drop=True)

del candidates, balanced_parts
gc.collect()

X_train = train_sample[feature_columns]
y_train = train_sample["Label"].astype(str)

classes = sorted(y_train.unique().tolist())

print(f"\nFinal training rows: {len(y_train):,}")
print(f"Features: {len(feature_columns)}")
print(f"Classes: {len(classes)}")

print("\nTraining class distribution:")
print(y_train.value_counts().to_string())

# ---------------------------------------------------------
# STEP 2: IMPUTATION
# ---------------------------------------------------------

print("\nStep 2: Preparing numerical features...")

imputer = SimpleImputer(strategy="median")

X_train_prepared = imputer.fit_transform(
    X_train
).astype(np.float32)

del X_train, train_sample
gc.collect()

print("Training matrix:", X_train_prepared.shape)

# ---------------------------------------------------------
# STEP 3: LOAD VALIDATION DATA
# ---------------------------------------------------------

print("\nStep 3: Loading validation split...")

validation_parts = []
row_position = 0

for chunk in pd.read_csv(
    MASTER_FILE,
    chunksize=CHUNK_SIZE,
):

    chunk_end = row_position + len(chunk)

    chunk_assignments = np.asarray(
        assignments[row_position:chunk_end]
    )

    validation_chunk = chunk.loc[
        chunk_assignments == 1
    ].copy()

    if not validation_chunk.empty:

        for col in feature_columns:
            validation_chunk[col] = pd.to_numeric(
                validation_chunk[col],
                errors="coerce",
            )

        validation_chunk.replace(
            [np.inf, -np.inf],
            np.nan,
            inplace=True,
        )

        validation_parts.append(
            validation_chunk[feature_columns + ["Label"]]
        )

    row_position = chunk_end

validation_data = pd.concat(
    validation_parts,
    ignore_index=True,
)

del validation_parts
gc.collect()

X_validation = imputer.transform(
    validation_data[feature_columns]
).astype(np.float32)

y_validation = validation_data["Label"].astype(str).to_numpy()

del validation_data
gc.collect()

print(f"Validation rows: {len(y_validation):,}")

missing_classes = sorted(
    set(y_validation) - set(classes)
)

if missing_classes:
    raise ValueError(
        f"Classes missing from training sample: {missing_classes}"
    )

# ---------------------------------------------------------
# STEP 4: DEFINE BOOSTING MODELS
# ---------------------------------------------------------

models = {

    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=80,
        learning_rate=0.08,
        max_depth=3,
        min_samples_leaf=5,
        subsample=0.8,
        max_features=0.8,
        random_state=RANDOM_STATE,
    ),

    "Hist Gradient Boosting": HistGradientBoostingClassifier(
        max_iter=120,
        learning_rate=0.1,
        max_leaf_nodes=31,
        max_bins=128,
        l2_regularization=1.0,
        early_stopping=False,
        random_state=RANDOM_STATE,
    ),
}

# ---------------------------------------------------------
# STEP 5: TRAIN AND EVALUATE
# ---------------------------------------------------------

comparison_rows = []

for model_name, model in models.items():

    safe_name = model_name.lower().replace(" ", "_")

    print("\n" + "=" * 70)
    print(f"TRAINING: {model_name}")
    print("=" * 70)

    model.fit(
        X_train_prepared,
        y_train,
    )

    # Save before evaluation.
    model_path = MODEL_DIR / f"{safe_name}.joblib"

    joblib.dump(
        {
            "model": model,
            "imputer": imputer,
            "feature_columns": feature_columns,
            "model_name": model_name,
            "classes": classes,
        },
        model_path,
        compress=3,
    )

    print(f"Model saved: {model_path}")

    predictions = model.predict(X_validation)

    accuracy = accuracy_score(
        y_validation,
        predictions,
    )

    report = classification_report(
        y_validation,
        predictions,
        labels=classes,
        output_dict=True,
        zero_division=0,
    )

    report_df = pd.DataFrame(report).transpose()

    report_df.to_csv(
        REPORT_DIR / f"{safe_name}_classification_report.csv"
    )

    matrix = confusion_matrix(
        y_validation,
        predictions,
        labels=classes,
    )

    pd.DataFrame(
        matrix,
        index=classes,
        columns=classes,
    ).to_csv(
        REPORT_DIR / f"{safe_name}_confusion_matrix.csv"
    )

    weighted = report["weighted avg"]
    macro = report["macro avg"]

    comparison_rows.append({
        "Model": model_name,
        "Validation Accuracy": accuracy,
        "Weighted Precision": weighted["precision"],
        "Weighted Recall": weighted["recall"],
        "Weighted F1": weighted["f1-score"],
        "Macro Precision": macro["precision"],
        "Macro Recall": macro["recall"],
        "Macro F1": macro["f1-score"],
    })

    print(f"\nAccuracy: {accuracy:.4f}")
    print(f"Weighted F1: {weighted['f1-score']:.4f}")
    print(f"Macro F1: {macro['f1-score']:.4f}")

    del predictions, model
    gc.collect()

# ---------------------------------------------------------
# STEP 6: SAVE COMPARISON
# ---------------------------------------------------------

comparison = pd.DataFrame(comparison_rows)

comparison = comparison.sort_values(
    "Macro F1",
    ascending=False,
)

comparison.to_csv(
    REPORT_DIR / "boosting_model_comparison.csv",
    index=False,
)

print("\n" + "=" * 70)
print("BOOSTING MODEL COMPARISON")
print("=" * 70)

print(comparison.to_string(index=False))

print("\nModels saved in:", MODEL_DIR)
print("Reports saved in:", REPORT_DIR)

print("\nBOOSTING MODEL TRAINING COMPLETED!")
