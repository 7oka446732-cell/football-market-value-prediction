
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib

from pathlib import Path
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

print("=" * 70)
print("STARTING MODEL EVALUATION")
print("=" * 70)

# =========================================================
# 1. PATHS
# =========================================================

DATA_DIR = Path("reports/prepared")
MODEL_DIR = Path("reports/models")
OUTPUT_DIR = Path("reports/evaluation")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# =========================================================
# 2. LOAD MODEL AND DATA
# =========================================================

model = joblib.load(
    MODEL_DIR / "best_market_value_model.pkl"
)

test = pd.read_csv(DATA_DIR / "test.csv")
holdout = pd.read_csv(DATA_DIR / "2026_holdout.csv")

numeric_features = [
    "age",
    "year",
    "month",
    "previous_market_value",
    "previous_value_change_pct",
    "days_since_previous_valuation"
]

feature_columns = numeric_features

print("\nModel and datasets loaded successfully")
print("Test records:", len(test))
print("2026 Holdout records:", len(holdout))

# =========================================================
# 3. EVALUATION FUNCTION
# =========================================================

def evaluate_dataset(data, dataset_name):

    X = data[feature_columns]
    actual = data["market_value_in_eur"]

    log_predictions = model.predict(X)

    predictions = np.expm1(log_predictions)
    predictions = np.maximum(predictions, 0)

    baseline = data["previous_market_value"].values

    metrics = {
        "Dataset": dataset_name,
        "Records": len(data),
        "MAE_EUR": mean_absolute_error(actual, predictions),
        "RMSE_EUR": np.sqrt(
            mean_squared_error(actual, predictions)
        ),
        "R2": r2_score(actual, predictions),
        "Log_MAE": mean_absolute_error(
            np.log1p(actual),
            log_predictions
        ),
        "Baseline_MAE_EUR": mean_absolute_error(
            actual,
            baseline
        )
    }

    predictions_df = pd.DataFrame({
        "player_id": data["player_id"],
        "date": data["date"],
        "actual_market_value": actual,
        "predicted_market_value": predictions,
        "previous_market_value": baseline,
        "absolute_error": np.abs(actual - predictions)
    })

    return metrics, predictions_df


# =========================================================
# 4. TEST EVALUATION
# =========================================================

print("\n" + "=" * 70)
print("2025 TEST EVALUATION")
print("=" * 70)

test_metrics, test_predictions = evaluate_dataset(
    test,
    "2025 Test"
)

for key, value in test_metrics.items():
    if isinstance(value, (float, np.floating)):
        print(f"{key}: {value:,.4f}")
    else:
        print(f"{key}: {value}")

test_predictions.to_csv(
    OUTPUT_DIR / "test_detailed_predictions.csv",
    index=False
)

# =========================================================
# 5. 2026 HOLDOUT EVALUATION
# =========================================================

print("\n" + "=" * 70)
print("2026 HOLDOUT EVALUATION")
print("=" * 70)

holdout_metrics, holdout_predictions = evaluate_dataset(
    holdout,
    "2026 Holdout"
)

for key, value in holdout_metrics.items():
    if isinstance(value, (float, np.floating)):
        print(f"{key}: {value:,.4f}")
    else:
        print(f"{key}: {value}")

holdout_predictions.to_csv(
    OUTPUT_DIR / "2026_holdout_predictions.csv",
    index=False
)

# =========================================================
# 6. SAVE METRICS
# =========================================================

metrics_df = pd.DataFrame([
    test_metrics,
    holdout_metrics
])

metrics_df.to_csv(
    OUTPUT_DIR / "evaluation_metrics.csv",
    index=False
)

# =========================================================
# 7. ERROR ANALYSIS BY MARKET VALUE
# =========================================================

print("\n" + "=" * 70)
print("ERROR ANALYSIS BY MARKET VALUE")
print("=" * 70)

bins = [
    -1,
    100_000,
    500_000,
    2_000_000,
    10_000_000,
    float("inf")
]

labels = [
    "0 - 100K",
    "100K - 500K",
    "500K - 2M",
    "2M - 10M",
    "Above 10M"
]

test_predictions["Value_Category"] = pd.cut(
    test_predictions["actual_market_value"],
    bins=bins,
    labels=labels
)

error_analysis = (
    test_predictions
    .groupby("Value_Category", observed=False)
    .agg(
        Records=("actual_market_value", "count"),
        Mean_Actual_Value=("actual_market_value", "mean"),
        Mean_Predicted_Value=("predicted_market_value", "mean"),
        MAE=("absolute_error", "mean")
    )
    .reset_index()
)

error_analysis.to_csv(
    OUTPUT_DIR / "error_analysis_by_value.csv",
    index=False
)

print(error_analysis.to_string(index=False))

# =========================================================
# 8. FEATURE IMPORTANCE
# =========================================================

print("\n" + "=" * 70)
print("FEATURE IMPORTANCE")
print("=" * 70)

random_forest = model.named_steps["model"]

importance_df = pd.DataFrame({
    "Feature": feature_columns,
    "Importance": random_forest.feature_importances_
})

importance_df = importance_df.sort_values(
    "Importance",
    ascending=False
)

importance_df.to_csv(
    OUTPUT_DIR / "feature_importance.csv",
    index=False
)

print(importance_df.to_string(index=False))

# =========================================================
# 9. VISUALIZATIONS
# =========================================================

# Actual vs Predicted
sample = test_predictions.sample(
    n=min(5000, len(test_predictions)),
    random_state=42
)

plt.figure(figsize=(9, 6))
plt.scatter(
    sample["actual_market_value"],
    sample["predicted_market_value"],
    alpha=0.3
)

max_value = max(
    sample["actual_market_value"].max(),
    sample["predicted_market_value"].max()
)

plt.plot(
    [0, max_value],
    [0, max_value],
    linestyle="--"
)

plt.xlabel("Actual Market Value (EUR)")
plt.ylabel("Predicted Market Value (EUR)")
plt.title("Actual vs Predicted Market Values")
plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "actual_vs_predicted.png",
    dpi=150
)
plt.close()

# Residual Distribution
residuals = (
    test_predictions["actual_market_value"] -
    test_predictions["predicted_market_value"]
)

plt.figure(figsize=(9, 6))
plt.hist(residuals, bins=60)
plt.xlabel("Prediction Error (EUR)")
plt.ylabel("Frequency")
plt.title("Prediction Error Distribution")
plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "residual_distribution.png",
    dpi=150
)
plt.close()

# Feature Importance
plt.figure(figsize=(9, 6))
plt.barh(
    importance_df["Feature"],
    importance_df["Importance"]
)
plt.xlabel("Importance")
plt.title("Random Forest Feature Importance")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "feature_importance.png",
    dpi=150
)
plt.close()

# MAE by Value Category
plt.figure(figsize=(9, 6))
plt.bar(
    error_analysis["Value_Category"].astype(str),
    error_analysis["MAE"]
)
plt.xlabel("Actual Market Value Category")
plt.ylabel("MAE (EUR)")
plt.title("Prediction Error by Market Value")
plt.xticks(rotation=25)
plt.tight_layout()
plt.savefig(
    OUTPUT_DIR / "mae_by_value_category.png",
    dpi=150
)
plt.close()

# =========================================================
# 10. FINAL SUMMARY
# =========================================================

print("\n" + "=" * 70)
print("EVALUATION FILES SAVED")
print("=" * 70)

for file in sorted(OUTPUT_DIR.glob("*")):
    print("-", file)

print("\n" + "=" * 70)
print("MODEL EVALUATION COMPLETED")
print("=" * 70)
