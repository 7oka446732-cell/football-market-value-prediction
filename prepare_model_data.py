
import pandas as pd
import numpy as np
from pathlib import Path

print("=" * 70)
print("STARTING DATA PREPARATION")
print("=" * 70)

# =========================================================
# 1. PATHS
# =========================================================

INPUT_FILE = Path("reports/features/model_dataset.csv")
OUTPUT_DIR = Path("reports/prepared")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# =========================================================
# 2. LOAD DATA
# =========================================================

df = pd.read_csv(INPUT_FILE, low_memory=False)
df["date"] = pd.to_datetime(df["date"], errors="coerce")

print(f"\nDataset loaded: {df.shape}")
print(f"Date range: {df['date'].min()} to {df['date'].max()}")

# =========================================================
# 3. REMOVE INVALID RECORDS
# =========================================================

initial_rows = len(df)

df = df.dropna(
    subset=["date", "market_value_in_eur", "previous_market_value"]
).copy()

df = df[
    (df["market_value_in_eur"] >= 0) &
    (df["previous_market_value"] >= 0)
].copy()

print(f"Invalid records removed: {initial_rows - len(df)}")

# =========================================================
# 4. SELECT FEATURES
# =========================================================

# We intentionally exclude:
# - player_id: identifier, not a predictive feature
# - date: retained for chronological splitting
# - current_club_id: current-row club may not be known
#   before the target valuation date
# - competition_id: same temporal availability concern
# - previous_2 and previous_3: optional historical features
#   with many missing values; start with a simpler baseline

numeric_features = [
    "age",
    "height_in_cm",
    "year",
    "month",
    "previous_market_value",
    "previous_value_change_pct",
    "days_since_previous_valuation"
]

categorical_features = [
    "position",
    "sub_position",
    "foot"
]

target = "market_value_in_eur"

required_columns = (
    numeric_features +
    categorical_features +
    [target, "date", "player_id"]
)

df = df[required_columns].copy()

# =========================================================
# 5. CHRONOLOGICAL SPLIT
# =========================================================

train = df[df["date"] < "2024-01-01"].copy()

validation = df[
    (df["date"] >= "2024-01-01") &
    (df["date"] < "2025-01-01")
].copy()

test = df[
    (df["date"] >= "2025-01-01") &
    (df["date"] < "2026-01-01")
].copy()

future_holdout = df[
    df["date"] >= "2026-01-01"
].copy()

print("\n" + "=" * 70)
print("CHRONOLOGICAL SPLIT")
print("=" * 70)

for name, part in [
    ("Training", train),
    ("Validation", validation),
    ("Testing", test),
    ("2026 Holdout", future_holdout)
]:
    print(
        f"{name}: {len(part):,} records | "
        f"{part['date'].min()} -> {part['date'].max()}"
    )

if train.empty or validation.empty or test.empty:
    raise ValueError(
        "One of the chronological splits is empty. "
        "Check the dataset date range."
    )

# =========================================================
# 6. HANDLE MISSING VALUES
# Fit imputation values using TRAINING data only
# =========================================================

numeric_medians = {}

for column in numeric_features:
    median_value = train[column].median()

    if pd.isna(median_value):
        median_value = 0

    numeric_medians[column] = median_value

    for part in [train, validation, test, future_holdout]:
        part[column] = part[column].fillna(median_value)

# Handle categorical missing values
for column in categorical_features:
    for part in [train, validation, test, future_holdout]:
        part[column] = (
            part[column]
            .fillna("Unknown")
            .astype(str)
        )

# =========================================================
# 7. HANDLE EXTREME VALUES
# =========================================================

# Market values are heavily right-skewed.
# log1p creates a more manageable target for modeling.
for part in [train, validation, test, future_holdout]:
    part["target_log"] = np.log1p(part[target])

# =========================================================
# 8. SAVE PREPARED DATA
# =========================================================

metadata_columns = ["player_id", "date", target, "target_log"]

model_columns = (
    numeric_features +
    categorical_features
)

for name, part in [
    ("train", train),
    ("validation", validation),
    ("test", test),
    ("2026_holdout", future_holdout)
]:
    output_columns = metadata_columns + model_columns

    part[output_columns].to_csv(
        OUTPUT_DIR / f"{name}.csv",
        index=False
    )

# =========================================================
# 9. SAVE PREPARATION REPORT
# =========================================================

split_report = []

for name, part in [
    ("Training", train),
    ("Validation", validation),
    ("Testing", test),
    ("2026 Holdout", future_holdout)
]:
    split_report.append({
        "Dataset": name,
        "Records": len(part),
        "Unique_Players": part["player_id"].nunique(),
        "Start_Date": part["date"].min(),
        "End_Date": part["date"].max(),
        "Mean_Market_Value": part[target].mean(),
        "Median_Market_Value": part[target].median()
    })

pd.DataFrame(split_report).to_csv(
    OUTPUT_DIR / "split_report.csv",
    index=False
)

pd.DataFrame({
    "Feature": numeric_features,
    "Training_Median_Used": [
        numeric_medians[column]
        for column in numeric_features
    ]
}).to_csv(
    OUTPUT_DIR / "imputation_report.csv",
    index=False
)

# =========================================================
# 10. FINAL VALIDATION
# =========================================================

print("\n" + "=" * 70)
print("FINAL VALIDATION")
print("=" * 70)

for name, part in [
    ("Training", train),
    ("Validation", validation),
    ("Testing", test),
    ("2026 Holdout", future_holdout)
]:
    print(f"\n{name}")
    print(f"Rows: {len(part):,}")
    print(f"Missing values: {part[model_columns].isnull().sum().sum()}")
    print(f"Target missing: {part[target].isnull().sum()}")

print("\nSaved files:")
for file in sorted(OUTPUT_DIR.glob("*.csv")):
    print(f"- {file}")

print("\n" + "=" * 70)
print("DATA PREPARATION COMPLETED")
print("=" * 70)

