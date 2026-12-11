
import pandas as pd
import numpy as np
from pathlib import Path

print("=" * 70)
print("STARTING COLD-START ANALYSIS")
print("=" * 70)

# =========================================================
# 1. PATHS
# =========================================================

VALUATIONS_PATH = Path("cleaned_data/player_valuations.csv")

PREDICTIONS_2025_PATH = Path(
    "reports/final_audit/2025_group_predictions.csv"
)

PREDICTIONS_2026_PATH = Path(
    "reports/final_audit/2026_group_predictions.csv"
)

OUTPUT_DIR = Path("reports/cold_start")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "market_value_in_eur"

# =========================================================
# 2. LOAD DATA
# =========================================================

print("\nLoading data...")

valuations = pd.read_csv(
    VALUATIONS_PATH,
    usecols=["player_id", "date", TARGET]
)

predictions_2025 = pd.read_csv(PREDICTIONS_2025_PATH)
predictions_2026 = pd.read_csv(PREDICTIONS_2026_PATH)

print("Valuations:", valuations.shape)
print("2025 predictions:", predictions_2025.shape)
print("2026 predictions:", predictions_2026.shape)

# =========================================================
# 3. PREPARE HISTORICAL VALUATION COUNTS
# =========================================================

print("\nCalculating previous valuation counts...")

valuations["date"] = pd.to_datetime(
    valuations["date"],
    errors="coerce"
)

valuations = valuations.dropna(
    subset=["player_id", "date", TARGET]
)

valuations = valuations.sort_values(
    ["player_id", "date"]
).copy()

# Number of records up to and including the current record
valuations["valuation_count"] = (
    valuations.groupby("player_id").cumcount() + 1
)

# Keep history records for the as-of lookup
history = valuations[
    ["player_id", "date", "valuation_count"]
].copy()

history = history.rename(
    columns={
        "date": "previous_record_date",
        "valuation_count": "prior_valuation_count"
    }
)

# =========================================================
# 4. ADD PRIOR COUNTS TO PREDICTIONS
# =========================================================

def add_prior_counts(predictions, period_name):

    data = predictions.copy()

    data["date"] = pd.to_datetime(
        data["date"],
        errors="coerce"
    )

    data = data.dropna(
        subset=["player_id", "date"]
    ).copy()

    # merge_asof requires sorting by the merge key
    data = data.sort_values(
        ["date", "player_id"]
    )

    history_sorted = history.sort_values(
        ["previous_record_date", "player_id"]
    )

    result = pd.merge_asof(
        data,
        history_sorted,
        left_on="date",
        right_on="previous_record_date",
        by="player_id",
        direction="backward",
        allow_exact_matches=False
    )

    result["prior_valuation_count"] = (
        result["prior_valuation_count"]
        .fillna(0)
        .astype(int)
    )

    result["History_Group"] = pd.cut(
        result["prior_valuation_count"],
        bins=[-1, 0, 1, 2, 5, np.inf],
        labels=[
            "0 previous",
            "1 previous",
            "2 previous",
            "3-5 previous",
            "6+ previous"
        ]
    )

    result["Period"] = period_name

    return result


predictions_2025 = add_prior_counts(
    predictions_2025,
    "2025"
)

predictions_2026 = add_prior_counts(
    predictions_2026,
    "2026"
)

# =========================================================
# 5. METRICS FUNCTION
# =========================================================

def calculate_metrics(group):

    actual = group[TARGET].to_numpy()

    model_pred = group["Predicted_Value"].to_numpy()

    baseline_pred = group["previous_market_value"].to_numpy()

    model_mae = np.mean(
        np.abs(actual - model_pred)
    )

    baseline_mae = np.mean(
        np.abs(actual - baseline_pred)
    )

    improvement = np.nan

    if baseline_mae > 0:
        improvement = (
            (baseline_mae - model_mae)
            / baseline_mae
        ) * 100

    return {
        "Records": len(group),
        "Unique_Players": group["player_id"].nunique(),
        "Model_MAE": model_mae,
        "Baseline_MAE": baseline_mae,
        "Improvement_Percent": improvement,
        "Mean_Actual_Value": actual.mean(),
        "Mean_Model_Prediction": model_pred.mean()
    }


# =========================================================
# 6. PERFORMANCE BY HISTORY GROUP
# =========================================================

print("\n" + "=" * 70)
print("PERFORMANCE BY PREVIOUS VALUATION COUNT")
print("=" * 70)

all_predictions = pd.concat(
    [predictions_2025, predictions_2026],
    ignore_index=True
)

history_results = []

for (period, player_group, history_group), group in (
    all_predictions.groupby(
        ["Period", "Player_Group", "History_Group"],
        observed=True
    )
):

    metrics = calculate_metrics(group)

    history_results.append({
        "Period": period,
        "Player_Group": player_group,
        "History_Group": str(history_group),
        **metrics
    })

history_report = pd.DataFrame(history_results)

print(
    history_report.to_string(index=False)
)

history_report.to_csv(
    OUTPUT_DIR / "performance_by_history_count.csv",
    index=False
)

# =========================================================
# 7. PERFORMANCE BY AGE GROUP
# =========================================================

print("\n" + "=" * 70)
print("PERFORMANCE BY AGE GROUP")
print("=" * 70)

if "age" in all_predictions.columns:

    all_predictions["Age_Group"] = pd.cut(
        all_predictions["age"],
        bins=[0, 19, 24, 29, 100],
        labels=[
            "Under 20",
            "20-24",
            "25-29",
            "30+"
        ]
    )

    age_results = []

    for (period, player_group, age_group), group in (
        all_predictions.groupby(
            ["Period", "Player_Group", "Age_Group"],
            observed=True
        )
    ):

        metrics = calculate_metrics(group)

        age_results.append({
            "Period": period,
            "Player_Group": player_group,
            "Age_Group": str(age_group),
            **metrics
        })

    age_report = pd.DataFrame(age_results)

    print(age_report.to_string(index=False))

    age_report.to_csv(
        OUTPUT_DIR / "performance_by_age.csv",
        index=False
    )

else:
    print("Age column is not available.")

# =========================================================
# 8. PERFORMANCE BY POSITION
# =========================================================

print("\n" + "=" * 70)
print("PERFORMANCE BY POSITION")
print("=" * 70)

position_column = None

for candidate in ["position", "sub_position"]:

    if candidate in all_predictions.columns:
        position_column = candidate
        break

if position_column:

    position_results = []

    for (period, player_group, position), group in (
        all_predictions.groupby(
            ["Period", "Player_Group", position_column],
            dropna=False
        )
    ):

        metrics = calculate_metrics(group)

        position_results.append({
            "Period": period,
            "Player_Group": player_group,
            "Position": str(position),
            **metrics
        })

    position_report = pd.DataFrame(position_results)

    print(position_report.to_string(index=False))

    position_report.to_csv(
        OUTPUT_DIR / "performance_by_position.csv",
        index=False
    )

else:
    print("No position column found.")

# =========================================================
# 9. COLD-START SUMMARY
# =========================================================

print("\n" + "=" * 70)
print("COLD-START SUMMARY")
print("=" * 70)

summary = []

for period, group in all_predictions.groupby("Period"):

    unseen = group[
        group["Player_Group"] == "Unseen Players"
    ]

    summary.append({
        "Period": period,
        "Unseen_Records": len(unseen),
        "Unseen_Players": unseen["player_id"].nunique(),
        "Minimum_Prior_Valuations": (
            unseen["prior_valuation_count"].min()
            if len(unseen) else np.nan
        ),
        "Median_Prior_Valuations": (
            unseen["prior_valuation_count"].median()
            if len(unseen) else np.nan
        ),
        "Maximum_Prior_Valuations": (
            unseen["prior_valuation_count"].max()
            if len(unseen) else np.nan
        ),
        "Zero_History_Records": (
            unseen["prior_valuation_count"].eq(0).sum()
        )
    })

summary_report = pd.DataFrame(summary)

print(summary_report.to_string(index=False))

summary_report.to_csv(
    OUTPUT_DIR / "unseen_player_history_summary.csv",
    index=False
)

# =========================================================
# 10. SAVE ENRICHED PREDICTIONS
# =========================================================

predictions_2025.to_csv(
    OUTPUT_DIR / "2025_predictions_with_history.csv",
    index=False
)

predictions_2026.to_csv(
    OUTPUT_DIR / "2026_predictions_with_history.csv",
    index=False
)

# =========================================================
# 11. FINAL OUTPUT
# =========================================================

print("\n" + "=" * 70)
print("COLD-START ANALYSIS COMPLETED")
print("=" * 70)

for file in sorted(OUTPUT_DIR.glob("*.csv")):
    print("-", file)

print("\nAll reports saved successfully.")
