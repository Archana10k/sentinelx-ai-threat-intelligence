
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = ROOT / "reports" / "models"
OUTPUT_DIR = ROOT / "reports" / "error_analysis"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_FILES = {
    "SGD Baseline": "validation_sgd_confusion_matrix.csv",
    "Decision Tree": "decision_tree_confusion_matrix.csv",
    "Random Forest": "random_forest_confusion_matrix.csv",
    "Extra Trees": "extra_trees_confusion_matrix.csv",
    "Gradient Boosting": "gradient_boosting_confusion_matrix.csv",
    "Hist Gradient Boosting": "hist_gradient_boosting_confusion_matrix.csv",
}

all_class_results = []
all_pair_results = []
all_summary = []

print("=" * 75)
print("SENTINELX - DETAILED MODEL ERROR ANALYSIS")
print("=" * 75)

for model_name, filename in MODEL_FILES.items():

    path = REPORT_DIR / filename

    if not path.exists():
        print(f"\nWARNING: Missing confusion matrix: {filename}")
        continue

    print(f"\nAnalyzing: {model_name}")

    matrix = pd.read_csv(path, index_col=0)

    matrix.index = matrix.index.astype(str).str.strip()
    matrix.columns = matrix.columns.astype(str).str.strip()

    matrix = matrix.apply(pd.to_numeric, errors="coerce").fillna(0)

    # Keep only classes available in both matrix dimensions.
    labels = [label for label in matrix.index if label in matrix.columns]
    matrix = matrix.loc[labels, labels]

    if matrix.empty:
        print("WARNING: Empty or invalid confusion matrix.")
        continue

    total = matrix.to_numpy().sum()
    correct = sum(matrix.loc[label, label] for label in labels)
    accuracy = correct / total if total else 0

    benign_label = next(
        (label for label in labels if label.upper() == "BENIGN"),
        None
    )

    benign_to_attack = 0
    attack_to_benign = 0

    if benign_label is not None:
        benign_to_attack = (
            matrix.loc[benign_label].sum()
            - matrix.loc[benign_label, benign_label]
        )

        attack_to_benign = (
            matrix[benign_label].sum()
            - matrix.loc[benign_label, benign_label]
        )

    all_summary.append({
        "model": model_name,
        "total_samples": int(total),
        "accuracy": accuracy,
        "benign_false_alarms": int(benign_to_attack),
        "attacks_missed_as_benign": int(attack_to_benign),
    })

    for label in labels:

        tp = matrix.loc[label, label]
        actual = matrix.loc[label].sum()
        predicted = matrix[label].sum()

        fn = actual - tp
        fp = predicted - tp

        recall = tp / actual if actual else 0
        precision = tp / predicted if predicted else 0

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0
        )

        all_class_results.append({
            "model": model_name,
            "class": label,
            "true_positive": int(tp),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "actual_support": int(actual),
            "predicted_count": int(predicted),
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
        })

        # Record every incorrect actual -> predicted class pair.
        for predicted_label in labels:
            if label == predicted_label:
                continue

            count = matrix.loc[label, predicted_label]

            if count > 0:
                all_pair_results.append({
                    "model": model_name,
                    "actual_class": label,
                    "predicted_class": predicted_label,
                    "misclassified_count": int(count),
                })

    print(f"Accuracy: {accuracy:.4%}")
    print(f"False alarms on BENIGN: {int(benign_to_attack)}")
    print(f"Attacks missed as BENIGN: {int(attack_to_benign)}")

# Save class-wise results.
class_df = pd.DataFrame(all_class_results)
pair_df = pd.DataFrame(all_pair_results)
summary_df = pd.DataFrame(all_summary)

if class_df.empty:
    raise RuntimeError(
        "No valid confusion matrices were processed. "
        "Check filenames and CSV formats."
    )

class_df.to_csv(
    OUTPUT_DIR / "classwise_error_metrics.csv",
    index=False
)

summary_df.to_csv(
    OUTPUT_DIR / "model_error_summary.csv",
    index=False
)

if not pair_df.empty:
    pair_df = pair_df.sort_values(
        ["model", "misclassified_count"],
        ascending=[True, False]
    )

    pair_df.to_csv(
        OUTPUT_DIR / "misclassified_attack_pairs.csv",
        index=False
    )

# Extract attacks incorrectly predicted as BENIGN.
if benign_label is not None:
    missed = pair_df[
        pair_df["predicted_class"].str.upper() == "BENIGN"
    ].copy()

    missed.to_csv(
        OUTPUT_DIR / "attacks_missed_as_benign.csv",
        index=False
    )

# Plot top 20 most frequent misclassification pairs.
if not pair_df.empty:
    top_pairs = (
        pair_df.groupby(
            ["actual_class", "predicted_class"]
        )["misclassified_count"]
        .sum()
        .sort_values(ascending=False)
        .head(20)
        .sort_values()
    )

    plt.figure(figsize=(12, 9))
    top_pairs.plot(kind="barh")
    plt.title("Top 20 Misclassification Pairs Across Models")
    plt.xlabel("Total Misclassified Predictions")
    plt.ylabel("Actual Class -> Predicted Class")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "top_misclassification_pairs.png",
        dpi=200
    )
    plt.close()

# Plot attack recall for each model.
recall_table = class_df.pivot(
    index="class",
    columns="model",
    values="recall"
)

recall_table.to_csv(
    OUTPUT_DIR / "model_class_recall_matrix.csv"
)

plt.figure(figsize=(14, 9))
recall_table.plot(kind="bar", figsize=(14, 9))
plt.title("Class-wise Recall Comparison Across Models")
plt.ylabel("Recall")
plt.xlabel("Traffic Class")
plt.xticks(rotation=60, ha="right")
plt.legend(title="Model", bbox_to_anchor=(1.02, 1))
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "classwise_recall_comparison.png",
    dpi=200
)
plt.close()

print("\n" + "=" * 75)
print("ERROR ANALYSIS COMPLETED")
print("=" * 75)

print(f"\nModels analyzed: {len(summary_df)}")
print(f"Output directory: {OUTPUT_DIR}")

print("\nGenerated files:")
for file in sorted(OUTPUT_DIR.iterdir()):
    print(f" - {file.name}")

print("\nTop 10 misclassification pairs:")
if not pair_df.empty:
    print(
        pair_df.sort_values(
            "misclassified_count",
            ascending=False
        ).head(10).to_string(index=False)
    )
