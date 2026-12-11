
import pandas as pd
import numpy as np

from pathlib import Path

# ============================================================
# 1. PATHS
# ============================================================

DATA_DIR = Path("cleaned_data")
REPORT_DIR = Path("reports")
FEATURE_DIR = REPORT_DIR / "features"

FEATURE_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# 2. LOAD DATA
# ============================================================

print("=" * 70)
print("STARTING FEATURE ENGINEERING")
print("=" * 70)

players = pd.read_csv(DATA_DIR / "players.csv", low_memory=False)
valuations = pd.read_csv(
    DATA_DIR / "player_valuations.csv",
    low_memory=False
)

print(f"Players loaded: {len(players):,}")
print(f"Valuations loaded: {len(valuations):,}")

# ============================================================
# 3. PREPARE DATES
# ============================================================

players["date_of_birth"] = pd.to_datetime(
    players["date_of_birth"],
    errors="coerce"
)

valuations["date"] = pd.to_datetime(
    valuations["date"],
    errors="coerce"
)

valuations["market_value_in_eur"] = pd.to_numeric(
    valuations["market_value_in_eur"],
    errors="coerce"
)

# ============================================================
# 4. MERGE PLAYER FEATURES
# ============================================================

player_features = [
    "player_id",
    "date_of_birth",
    "position",
    "sub_position",
    "foot",
    "height_in_cm"
]

df = valuations.merge(
    players[player_features],
    on="player_id",
    how="left",
    validate="many_to_one"
)

# ============================================================
# 5. SORT HISTORICAL VALUATIONS
# ============================================================

df = df.sort_values(
    ["player_id", "date"]
).reset_index(drop=True)

# ============================================================
# 6. CREATE AGE FEATURE
# ============================================================

df["age"] = (
    (df["date"] - df["date_of_birth"]).dt.days / 365.25
)

# ============================================================
# 7. CREATE TIME FEATURES
# ============================================================

df["year"] = df["date"].dt.year
df["month"] = df["date"].dt.month

# ============================================================
# 8. CREATE HISTORICAL VALUE FEATURES
# ============================================================

grouped = df.groupby("player_id", sort=False)

df["previous_market_value"] = (
    grouped["market_value_in_eur"].shift(1)
)

df["previous_2_market_value"] = (
    grouped["market_value_in_eur"].shift(2)
)

df["previous_3_market_value"] = (
    grouped["market_value_in_eur"].shift(3)
)

# ============================================================
# 9. PREVIOUS VALUE CHANGE
# ============================================================

df["previous_value_change_pct"] = np.where(
    df["previous_2_market_value"] > 0,
    (
        df["previous_market_value"]
        - df["previous_2_market_value"]
    ) / df["previous_2_market_value"],
    np.nan
)

# ============================================================
# 10. DAYS SINCE PREVIOUS VALUATION
# ============================================================

df["previous_valuation_date"] = (
    grouped["date"].shift(1)
)

df["days_since_previous_valuation"] = (
    df["date"] - df["previous_valuation_date"]
).dt.days

# ============================================================
# 11. SELECT MODEL FEATURES
# ============================================================

feature_columns = [
    "player_id",
    "date",
    "age",
    "position",
    "sub_position",
    "foot",
    "height_in_cm",
    "current_club_id",
    "player_club_domestic_competition_id",
    "year",
    "month",
    "previous_market_value",
    "previous_2_market_value",
    "previous_3_market_value",
    "previous_value_change_pct",
    "days_since_previous_valuation",
    "market_value_in_eur"
]

model_data = df[feature_columns].copy()

# Remove first valuation of each player:
# No previous market value is available for these records.

before = len(model_data)

model_data = model_data.dropna(
    subset=["previous_market_value", "market_value_in_eur"]
).copy()

removed = before - len(model_data)

# ============================================================
# 12. CREATE LOG TARGET
# ============================================================

model_data["log_market_value"] = np.log1p(
    model_data["market_value_in_eur"]
)

# ============================================================
# 13. SAVE DATASET
# ============================================================

output_path = FEATURE_DIR / "model_dataset.csv"

model_data.to_csv(
    output_path,
    index=False
)

# ============================================================
# 14. SAVE FEATURE REPORT
# ============================================================

feature_report = pd.DataFrame({
    "Feature": model_data.columns,
    "Data_Type": model_data.dtypes.astype(str).values,
    "Missing_Count": model_data.isnull().sum().values,
    "Missing_Percentage": (
        model_data.isnull().mean().values * 100
    ).round(2)
})

feature_report.to_csv(
    FEATURE_DIR / "feature_report.csv",
    index=False
)

# ============================================================
# 15. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("FEATURE ENGINEERING SUMMARY")
print("=" * 70)

print(f"Original valuation records: {before:,}")
print(f"Records without previous value removed: {removed:,}")
print(f"Final modeling records: {len(model_data):,}")
print(f"Unique players: {model_data['player_id'].nunique():,}")
print(f"Features and target columns: {len(model_data.columns)}")

print("\nTarget statistics:")
print(model_data["market_value_in_eur"].describe())

print("\nMissing values in final dataset:")
print(model_data.isnull().sum().to_string())

print("\nSaved files:")
print(output_path)
print(FEATURE_DIR / "feature_report.csv")

print("\n" + "=" * 70)
print("FEATURE ENGINEERING COMPLETED")
print("=" * 70)
