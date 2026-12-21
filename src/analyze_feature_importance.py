
from pathlib import Path
import gc

import joblib
import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[1]

MODEL_DIR = ROOT / "data" / "models"
REPORT_DIR = ROOT / "reports" / "models"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_FILES = {
    "Decision Tree": "decision_tree.joblib",
    "Random Forest": "random_forest.joblib",
    "Extra Trees": "extra_trees.joblib",
}

print("=" * 70)
print("SENTINELX - FEATURE IMPORTANCE ANALYSIS")
print("=" * 70)

importance_tables = []

for model_name, filename in MODEL_FILES.items():

    model_path = MODEL_DIR / filename

    if not model_path.exists():
        print(f"\nWARNING: Model not found: {model_path}")
        continue

    print(f"\nAnalysing {model_name}...")

    artifact = joblib.load(model_path)

    model = artifact["model"]
    feature_columns = artifact["feature_columns"]

    if not hasattr(model, "feature_importances_"):
        print(f"Feature importance unavailable for {model_name}")
        continue

    importances = model.feature_importances_

    if len(importances) != len(feature_columns):
        raise ValueError(
            f"Feature count mismatch in {model_name}"
        )

    result = pd.DataFrame({
        "Feature": feature_columns,
        "Importance": importances,
        "Model": model_name,
    })

    result = result.sort_values(
        "Importance",
        ascending=False
    )

    output_file = (
        REPORT_DIR /
        f"{model_name.lower().replace(' ', '_')}_feature_importance.csv"
    )

    result.to_csv(output_file, index=False)

    importance_tables.append(result)

    print("\nTop 10 features:")

    print(
        result.head(10)[["Feature", "Importance"]]
        .to_string(index=False)
    )

    print(f"Saved: {output_file}")

    del artifact, model, result
    gc.collect()


if not importance_tables:
    raise RuntimeError(
        "No model importance results were generated. "
        "Check saved model files."
    )


# ---------------------------------------------------------
# COMBINE RESULTS FROM ALL MODELS
# ---------------------------------------------------------

print("\nCombining feature importance results...")

combined = pd.concat(
    importance_tables,
    ignore_index=True
)

combined.to_csv(
    REPORT_DIR / "all_model_feature_importance.csv",
    index=False
)

pivot = combined.pivot_table(
    index="Feature",
    columns="Model",
    values="Importance",
    fill_value=0
)

pivot["Average Importance"] = pivot.mean(axis=1)

pivot = pivot.sort_values(
    "Average Importance",
    ascending=False
)

summary_path = REPORT_DIR / "feature_importance_summary.csv"

pivot.to_csv(summary_path)


# ---------------------------------------------------------
# TOP 20 FEATURE VISUALIZATION
# ---------------------------------------------------------

top_features = pivot.head(20).sort_values(
    "Average Importance"
)

plt.figure(figsize=(12, 9))

plt.barh(
    top_features.index,
    top_features["Average Importance"]
)

plt.xlabel("Average Feature Importance")
plt.ylabel("Network Traffic Features")
plt.title("SentinelX - Top 20 Important Features")

plt.tight_layout()

chart_path = REPORT_DIR / "top_20_feature_importance.png"

plt.savefig(
    chart_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()


# ---------------------------------------------------------
# FINAL OUTPUT
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("TOP 20 FEATURES ACROSS TREE MODELS")
print("=" * 70)

print(
    pivot.head(20).to_string()
)

print("\nGenerated files:")
print("1. all_model_feature_importance.csv")
print("2. feature_importance_summary.csv")
print("3. top_20_feature_importance.png")

print("\nFEATURE IMPORTANCE ANALYSIS COMPLETED!")
