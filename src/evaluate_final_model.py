
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT / "data" / "processed" / "master_dataset.csv"
ASSIGNMENT_FILE = ROOT / "data" / "group_aware" / "row_split_assignment.npy"

ANN_MODEL = ROOT / "data" / "models" / "deep_learning" / "sentinelx_ann.pth"
ANN_PREPROCESS = ROOT / "data" / "models" / "deep_learning" / "ann_preprocessing.joblib"

OUTPUT_DIR = ROOT / "reports" / "final_evaluation"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 50000
BATCH_SIZE = 2048

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 70)
print("SENTINELX - UNTOUCHED TEST EVALUATION")
print("=" * 70)

# -------------------------------------------------
# 1. Load the best ANN model and preprocessing
# -------------------------------------------------

if not ANN_MODEL.exists() or not ANN_PREPROCESS.exists():
    raise FileNotFoundError(
        "ANN model artifacts are missing. Complete ANN training first."
    )

checkpoint = torch.load(
    ANN_MODEL,
    map_location="cpu",
    weights_only=False
)

preprocessing = joblib.load(ANN_PREPROCESS)

feature_columns = preprocessing["feature_columns"]
imputer = preprocessing["imputer"]
scaler = preprocessing["scaler"]
label_encoder = preprocessing["label_encoder"]

class_names = label_encoder.classes_
num_classes = len(class_names)

class TrafficANN(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(0.30),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.15),
            nn.Linear(64, output_size),
        )

    def forward(self, x):
        return self.network(x)


model = TrafficANN(
    checkpoint["input_size"],
    checkpoint["output_size"]
)

model.load_state_dict(checkpoint["model_state_dict"])
model.to(DEVICE)
model.eval()

print("Loaded ANN model.")
print("Device:", DEVICE)
print("Classes:", num_classes)

# -------------------------------------------------
# 2. Read ONLY the untouched test split
# -------------------------------------------------

assignments = np.load(ASSIGNMENT_FILE, mmap_mode="r")

y_true_parts = []
y_pred_parts = []

offset = 0
test_rows = 0

print("\nReading untouched test records...")

for chunk_number, chunk in enumerate(
    pd.read_csv(DATA_FILE, chunksize=CHUNK_SIZE, low_memory=False),
    start=1
):
    end = offset + len(chunk)

    if end > len(assignments):
        raise ValueError("Split assignment is shorter than the dataset.")

    split = assignments[offset:end]
    offset = end

    test_chunk = chunk.loc[split == 2]

    if test_chunk.empty:
        continue

    X = test_chunk[feature_columns].apply(
        pd.to_numeric, errors="coerce"
    )
    X = X.replace([np.inf, -np.inf], np.nan)

    X = imputer.transform(X.to_numpy(dtype=np.float32))
    X = scaler.transform(X).astype(np.float32)

    y = label_encoder.transform(test_chunk["Label"].astype(str))

    predictions = []

    with torch.no_grad():
        for start in range(0, len(X), BATCH_SIZE):
            batch = torch.from_numpy(
                X[start:start + BATCH_SIZE]
            ).to(DEVICE)

            logits = model(batch)
            predictions.extend(
                torch.argmax(logits, dim=1).cpu().numpy()
            )

    y_true_parts.append(y)
    y_pred_parts.append(np.asarray(predictions))

    test_rows += len(y)
    print(f"Processed test records: {test_rows:,}")

if offset != len(assignments):
    raise ValueError("Dataset and split assignment lengths do not match.")

if not y_true_parts:
    raise RuntimeError("No test records were found.")

y_true = np.concatenate(y_true_parts)
y_pred = np.concatenate(y_pred_parts)

# -------------------------------------------------
# 3. Calculate final test metrics
# -------------------------------------------------

accuracy = accuracy_score(y_true, y_pred)
balanced = balanced_accuracy_score(y_true, y_pred)
macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
weighted = f1_score(y_true, y_pred, average="weighted", zero_division=0)

summary = pd.DataFrame([{
    "model": "SentinelX PyTorch ANN",
    "test_records": len(y_true),
    "accuracy": accuracy,
    "balanced_accuracy": balanced,
    "macro_f1": macro,
    "weighted_f1": weighted,
    "test_split_used_for_training": False,
}])

summary.to_csv(
    OUTPUT_DIR / "final_test_summary.csv",
    index=False
)

report = classification_report(
    y_true,
    y_pred,
    labels=np.arange(num_classes),
    target_names=class_names,
    output_dict=True,
    zero_division=0
)

pd.DataFrame(report).transpose().to_csv(
    OUTPUT_DIR / "final_test_classification_report.csv"
)

matrix = confusion_matrix(
    y_true,
    y_pred,
    labels=np.arange(num_classes)
)

pd.DataFrame(
    matrix,
    index=class_names,
    columns=class_names
).to_csv(OUTPUT_DIR / "final_test_confusion_matrix.csv")

# -------------------------------------------------
# 4. Calculate attacks missed as BENIGN
# -------------------------------------------------

benign_index = np.where(class_names == "BENIGN")[0]

if len(benign_index) == 1:
    benign_index = int(benign_index[0])

    missed_attacks = int(
        np.sum((y_true != benign_index) & (y_pred == benign_index))
    )

    actual_attacks = int(np.sum(y_true != benign_index))
else:
    missed_attacks = None
    actual_attacks = None

# -------------------------------------------------
# 5. Create confusion matrix visualization
# -------------------------------------------------

plt.figure(figsize=(15, 12))
plt.imshow(matrix, interpolation="nearest", aspect="auto")
plt.title("SentinelX ANN - Untouched Test Confusion Matrix")
plt.xlabel("Predicted class")
plt.ylabel("Actual class")
plt.xticks(range(num_classes), class_names, rotation=90)
plt.yticks(range(num_classes), class_names)
plt.colorbar()
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "final_test_confusion_matrix.png",
    dpi=200
)
plt.close()

# -------------------------------------------------
# 6. Save evaluation metadata
# -------------------------------------------------

metadata = {
    "evaluation": "untouched_test_set",
    "model": "SentinelX PyTorch ANN",
    "test_records": int(len(y_true)),
    "accuracy": float(accuracy),
    "balanced_accuracy": float(balanced),
    "macro_f1": float(macro),
    "weighted_f1": float(weighted),
    "attacks_missed_as_benign": missed_attacks,
    "actual_attack_records": actual_attacks,
    "test_split_used_for_training": False,
    "device": str(DEVICE),
}

with open(
    OUTPUT_DIR / "final_test_metadata.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(metadata, file, indent=4)

print("\n" + "=" * 70)
print("FINAL TEST EVALUATION COMPLETED")
print("=" * 70)
print(summary.to_string(index=False))
print("Attacks missed as BENIGN:", missed_attacks)
print("Reports:", OUTPUT_DIR)
