
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"

conflict_file = DATA_DIR / "label_conflict_details.csv"
output_file = DATA_DIR / "conflict_examples.csv"

print("=" * 65)
print("SENTINELX - CONFLICTING RECORD INSPECTION")
print("=" * 65)

# Load the conflict report
conflicts = pd.read_csv(conflict_file)

# Select 10 BENIGN-PortScan conflicts
selected = conflicts[
    conflicts["labels"].str.contains("BENIGN", na=False)
    & conflicts["labels"].str.contains("PortScan", na=False)
].head(10)

target_hashes = set(selected["feature_hash"].astype(str))

print("\nSelected conflicting fingerprints:", len(target_hashes))

examples = []

# Search for the selected fingerprints in all cleaned files
files = sorted(DATA_DIR.glob("*_cleaned.csv"))

for file in files:
    print("\nSearching:", file.name)

    for chunk in pd.read_csv(
        file,
        chunksize=50000,
        dtype=str,
        keep_default_na=False
    ):
        chunk.columns = chunk.columns.str.strip()

        labels = chunk["Label"].str.strip()
        features = chunk.drop(columns=["Label"])

        hashes = pd.util.hash_pandas_object(
            features,
            index=False
        ).map(lambda h: format(int(h), "016x"))

        mask = hashes.isin(target_hashes)

        if mask.any():
            matched = chunk.loc[mask].copy()
            matched.insert(0, "source_file", file.name)
            matched.insert(
                1,
                "feature_hash",
                hashes.loc[mask].values
            )
            examples.append(matched)

# Save the actual records
if examples:
    result = pd.concat(examples, ignore_index=True)
    result.to_csv(output_file, index=False)

    print("\nTotal matching records found:", len(result))

    print("\nLabel distribution:")
    print(result["Label"].value_counts().to_string())

    print("\nSource file distribution:")
    print(result["source_file"].value_counts().to_string())

    print("\nDetailed examples saved to:")
    print(output_file)

else:
    print("\nNo matching records found.")

print("\nInspection completed!")
