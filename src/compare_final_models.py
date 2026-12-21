
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "reports" / "models"
ERROR_DIR = ROOT / "reports" / "error_analysis"
DL_DIR = ROOT / "reports" / "deep_learning"
OUTPUT_DIR = ROOT / "reports" / "final_comparison"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("SENTINELX - FINAL VALIDATION MODEL COMPARISON")
print("=" * 70)

results = []

def add_result(name, accuracy, macro_f1, weighted_f1=None,
               balanced_accuracy=None):
    results.append({
        "model": name,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "balanced_accuracy": balanced_accuracy
    })


# ------------------------------------------------
# 1. Load ANN results, if training was completed
# ------------------------------------------------

ann_file = DL_DIR / "ann_validation_summary.csv"

if ann_file.exists():
    ann = pd.read_csv(ann_file).iloc[0]
    add_result(
        "PyTorch ANN",
        ann["accuracy"],
        ann["macro_f1"],
        ann.get("weighted_f1"),
        ann["balanced_accuracy"]
    )
else:
    print("\nANN report not found. Skipping ANN.")
    print("Run src/train_deep_learning.py first.")


# ------------------------------------------------
# 2. Load existing model comparison
# ------------------------------------------------

comparison_file = MODEL_DIR / "all_model_comparison.csv"

if comparison_file.exists():
    df = pd.read_csv(comparison_file)

    print("\nExisting model comparison columns:")
    print(list(df.columns))

    # Discover the likely columns rather than silently
    # assuming a particular report format.
    model_col = next(
        (c for c in df.columns if c.lower() in ["model", "model_name"]),
        None
    )

    if model_col is None:
        raise ValueError("Could not identify model column in all_model_comparison.csv")

    metric_aliases = {
        "accuracy": ["accuracy", "accuracy_score"],
        "macro_f1": ["macro_f1", "f1_macro", "macro avg f1-score"],
        "weighted_f1": ["weighted_f1", "f1_weighted", "weighted avg f1-score"],
        "balanced_accuracy": ["balanced_accuracy", "balanced acc"]
    }

    normalized = {c.lower().strip(): c for c in df.columns}

    for _, row in df.iterrows():
        values = {}

        for metric, aliases in metric_aliases.items():
            source = next(
                (normalized[a] for a in aliases if a in normalized),
                None
            )
            values[metric] = row[source] if source else None

        if values["macro_f1"] is None:
            continue

        add_result(
            str(row[model_col]),
            values["accuracy"],
            values["macro_f1"],
            values["weighted_f1"],
            values["balanced_accuracy"]
        )

else:
    print("\nExisting comparison file not found:", comparison_file)


# ------------------------------------------------
# 3. Add individual boosting results if available
# ------------------------------------------------

boost_file = MODEL_DIR / "boosting_model_comparison.csv"

if boost_file.exists():
    boost = pd.read_csv(boost_file)
    print("\nBoosting report columns:", list(boost.columns))

    model_col = next(
        (c for c in boost.columns if c.lower() in ["model", "model_name"]),
        None
    )

    if model_col:
        normalized = {c.lower().strip(): c for c in boost.columns}

        for _, row in boost.iterrows():
            macro_col = next(
                (normalized[c] for c in ["macro_f1", "macro avg f1-score"]
                 if c in normalized),
                None
            )

            accuracy_col = next(
                (normalized[c] for c in ["accuracy", "accuracy_score"]
                 if c in normalized),
                None
            )

            if macro_col:
                name = str(row[model_col])
                if not any(r["model"] == name for r in results):
                    add_result(
                        name,
                        row[accuracy_col] if accuracy_col else None,
                        row[macro_col]
                    )


# ------------------------------------------------
# 4. Remove duplicate model entries and sort
# ------------------------------------------------

if not results:
    raise RuntimeError(
        "No model results were found. Check your existing report files."
    )

result_df = pd.DataFrame(results)

# Prefer the latest ANN report and the unified comparison.
# Avoid silently combining duplicates from multiple reports.
result_df = result_df.drop_duplicates(
    subset=["model"], keep="first"
)

result_df = result_df.sort_values(
    "macro_f1", ascending=False
).reset_index(drop=True)

result_df.insert(0, "validation_rank", range(1, len(result_df) + 1))

result_df.to_csv(
    OUTPUT_DIR / "final_model_comparison.csv",
    index=False
)

# ------------------------------------------------
# 5. Create macro-F1 comparison chart
# ------------------------------------------------

plt.figure(figsize=(12, 7))
plt.barh(
    result_df["model"],
    result_df["macro_f1"]
)
plt.xlabel("Validation Macro-F1")
plt.ylabel("Model")
plt.title("SentinelX - Final Model Comparison")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "final_model_macro_f1.png",
    dpi=200
)
plt.close()

# ------------------------------------------------
# 6. Save model selection recommendation
# ------------------------------------------------

winner = result_df.iloc[0]

recommendation = [
    "SENTINELX MODEL SELECTION - VALIDATION ONLY",
    "=" * 55,
    f"Top model by macro-F1: {winner['model']}",
    f"Validation macro-F1: {winner['macro_f1']:.6f}",
    "",
    "This is a provisional candidate, not a final test result.",
    "Review rare-class recall, false alarms and missed attacks",
    "before selecting the production model.",
    "The untouched test split has not been evaluated here."
]

(OUTPUT_DIR / "selection_notes.txt").write_text(
    "\n".join(recommendation),
    encoding="utf-8"
)

print("\nFINAL VALIDATION COMPARISON")
print(result_df.to_string(index=False))
print("\nProvisional top candidate:", winner["model"])
print("Reports saved to:", OUTPUT_DIR)
