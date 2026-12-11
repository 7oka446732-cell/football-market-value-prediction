
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from pathlib import Path

# ============================================================
# 1. PROJECT PATHS
# ============================================================

DATA_DIR = Path("cleaned_data")
REPORT_DIR = Path("reports")
EDA_DIR = REPORT_DIR / "eda"

EDA_DIR.mkdir(parents=True, exist_ok=True)

players_path = DATA_DIR / "players.csv"
valuations_path = DATA_DIR / "player_valuations.csv"

# ============================================================
# 2. LOAD DATA
# ============================================================

print("=" * 70)
print("STARTING EXPLORATORY DATA ANALYSIS")
print("=" * 70)

players = pd.read_csv(players_path, low_memory=False)
valuations = pd.read_csv(valuations_path, low_memory=False)

print("\nData loaded successfully!")
print(f"Players: {len(players):,}")
print(f"Valuations: {len(valuations):,}")

# ============================================================
# 3. DATA PREPARATION
# ============================================================

players["date_of_birth"] = pd.to_datetime(
    players["date_of_birth"], errors="coerce"
)

valuations["date"] = pd.to_datetime(
    valuations["date"], errors="coerce"
)

valuations["market_value_in_eur"] = pd.to_numeric(
    valuations["market_value_in_eur"], errors="coerce"
)

# Merge selected player attributes.
# Current market value and highest market value are excluded
# to avoid using potentially future information.

selected_columns = [
    "player_id",
    "date_of_birth",
    "position",
    "sub_position",
    "foot",
    "height_in_cm"
]

analysis = valuations.merge(
    players[selected_columns],
    on="player_id",
    how="left",
    validate="many_to_one"
)

# Calculate age at the valuation date.
analysis["age"] = (
    (analysis["date"] - analysis["date_of_birth"]).dt.days / 365.25
)

analysis["year"] = analysis["date"].dt.year

print("\nMerged dataset:")
print(f"Rows: {len(analysis):,}")
print(f"Columns: {len(analysis.columns)}")

# ============================================================
# 4. BASIC DATA QUALITY CHECKS
# ============================================================

print("\n" + "=" * 70)
print("DATA QUALITY CHECKS")
print("=" * 70)

print("\nMissing values:")
print(analysis.isnull().sum().to_string())

print("\nDuplicate player-date records:")
duplicates = analysis.duplicated(
    subset=["player_id", "date"]
).sum()

print(f"Duplicate records: {duplicates:,}")

print("\nValuation date range:")
print("From:", analysis["date"].min())
print("To:", analysis["date"].max())

print("\nUnique players in valuation history:")
print(analysis["player_id"].nunique())

print("\nPlayers without a matching player profile:")
print(analysis["position"].isna().sum())

# ============================================================
# 5. MARKET VALUE ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("MARKET VALUE ANALYSIS")
print("=" * 70)

market_values = analysis["market_value_in_eur"].dropna()

print(market_values.describe().to_string())

print("\nMedian market value:")
print(f"{market_values.median():,.0f} EUR")

print("\nHighest market value:")
print(f"{market_values.max():,.0f} EUR")

# Log transformation for visualizing skewed values.
positive_values = market_values[market_values > 0]

plt.figure(figsize=(10, 6))
plt.hist(np.log10(positive_values), bins=50)
plt.title("Distribution of Log Market Values")
plt.xlabel("Log10(Market Value in EUR)")
plt.ylabel("Number of Valuations")
plt.tight_layout()
plt.savefig(EDA_DIR / "market_value_distribution.png", dpi=150)
plt.close()

# ============================================================
# 6. AGE ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("AGE ANALYSIS")
print("=" * 70)

valid_ages = analysis.loc[
    analysis["age"].between(15, 50),
    "age"
]

print(valid_ages.describe().to_string())

plt.figure(figsize=(10, 6))
plt.hist(valid_ages.dropna(), bins=35)
plt.title("Player Age at Valuation Date")
plt.xlabel("Age")
plt.ylabel("Number of Valuations")
plt.tight_layout()
plt.savefig(EDA_DIR / "age_distribution.png", dpi=150)
plt.close()

# Age versus market value.
age_value = analysis[
    analysis["age"].between(15, 50)
    & (analysis["market_value_in_eur"] > 0)
].dropna(subset=["age", "market_value_in_eur"])

sample = age_value.sample(
    n=min(10000, len(age_value)),
    random_state=42
)

plt.figure(figsize=(10, 6))
plt.scatter(
    sample["age"],
    sample["market_value_in_eur"],
    alpha=0.25
)
plt.yscale("log")
plt.title("Age vs Market Value")
plt.xlabel("Age")
plt.ylabel("Market Value (EUR, log scale)")
plt.tight_layout()
plt.savefig(EDA_DIR / "age_vs_market_value.png", dpi=150)
plt.close()

# ============================================================
# 7. POSITION ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("POSITION ANALYSIS")
print("=" * 70)

position_summary = (
    analysis.dropna(subset=["position"])
    .groupby("position")
    .agg(
        valuation_count=("market_value_in_eur", "count"),
        median_market_value=("market_value_in_eur", "median"),
        mean_market_value=("market_value_in_eur", "mean"),
        unique_players=("player_id", "nunique")
    )
    .sort_values("median_market_value", ascending=False)
)

print(position_summary.to_string())

position_summary.to_csv(
    EDA_DIR / "position_market_value_summary.csv"
)

plt.figure(figsize=(10, 6))
position_summary["median_market_value"].sort_values().plot(
    kind="barh"
)
plt.title("Median Market Value by Position")
plt.xlabel("Median Market Value (EUR)")
plt.ylabel("Position")
plt.tight_layout()
plt.savefig(EDA_DIR / "market_value_by_position.png", dpi=150)
plt.close()

# ============================================================
# 8. MARKET VALUE OVER TIME
# ============================================================

print("\n" + "=" * 70)
print("MARKET VALUE OVER TIME")
print("=" * 70)

yearly_summary = (
    analysis.dropna(subset=["year"])
    .groupby("year")
    .agg(
        valuation_count=("market_value_in_eur", "count"),
        median_market_value=("market_value_in_eur", "median"),
        unique_players=("player_id", "nunique")
    )
)

print(yearly_summary.to_string())

yearly_summary.to_csv(
    EDA_DIR / "yearly_market_value_summary.csv"
)

plt.figure(figsize=(12, 6))
plt.plot(
    yearly_summary.index,
    yearly_summary["median_market_value"],
    marker="o"
)
plt.title("Median Market Value Over Time")
plt.xlabel("Year")
plt.ylabel("Median Market Value (EUR)")
plt.tight_layout()
plt.savefig(EDA_DIR / "market_value_over_time.png", dpi=150)
plt.close()

# ============================================================
# 9. HEIGHT ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("HEIGHT ANALYSIS")
print("=" * 70)

height_data = analysis.dropna(
    subset=["height_in_cm", "market_value_in_eur"]
)

print(height_data["height_in_cm"].describe().to_string())

height_summary = (
    height_data.groupby(
        pd.cut(height_data["height_in_cm"], bins=5)
    )
    .agg(
        valuation_count=("market_value_in_eur", "count"),
        median_market_value=("market_value_in_eur", "median")
    )
)

print("\nHeight groups:")
print(height_summary.to_string())

# ============================================================
# 10. SAVE GENERAL SUMMARY
# ============================================================

summary = pd.DataFrame({
    "Metric": [
        "Players",
        "Valuation Records",
        "Unique Valued Players",
        "Missing Market Values",
        "Duplicate Player-Date Records",
        "Median Market Value EUR",
        "Maximum Market Value EUR",
        "First Valuation Date",
        "Last Valuation Date"
    ],
    "Value": [
        len(players),
        len(valuations),
        analysis["player_id"].nunique(),
        analysis["market_value_in_eur"].isna().sum(),
        duplicates,
        market_values.median(),
        market_values.max(),
        str(analysis["date"].min()),
        str(analysis["date"].max())
    ]
})

summary.to_csv(
    EDA_DIR / "eda_general_summary.csv",
    index=False
)

print("\n" + "=" * 70)
print("EDA ANALYSIS COMPLETED SUCCESSFULLY")
print("=" * 70)

print(f"\nReports saved in: {EDA_DIR}")
print("\nGenerated charts:")
for file in EDA_DIR.glob("*.png"):
    print("-", file.name)

print("\nGenerated reports:")
for file in EDA_DIR.glob("*.csv"):
    print("-", file.name)
