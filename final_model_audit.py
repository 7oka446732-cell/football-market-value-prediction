
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

print("=" * 70)
print("STARTING FINAL MODEL AUDIT")
print("=" * 70)

# =========================================================
# 1. PATHS
# =========================================================

DATA_DIR = Path("reports/prepared")
OUTPUT_DIR = Path("reports/final_audit")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "age",
    "year",
    "month",
    "previous_market_value",
    "previous_value_change_pct",
    "days_since_previous_valuation"
]

TARGET = "market_value_in_eur"

# =========================================================
# 2. LOAD DATA
# =========================================================

train = pd.read_csv(DATA_DIR / "train.csv")
validation = pd.read_csv(DATA_DIR / "validation.csv")
test = pd.read_csv(DATA_DIR / "test.csv")
holdout = pd.read_csv(DATA_DIR / "2026_holdout.csv")

model_2025 = joblib.load(
    "reports/improvement/best_model_2025_test.pkl"
)

model_2026 = joblib.load(
    "reports/improvement/best_model_2026_holdout.pkl"
)

print("\nData and models loaded successfully")

# =========================================================
# 3. METRICS FUNCTION
# =========================================================

def evaluate(actual, predicted):

    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    absolute_error = np.abs(actual - predicted)

    nonzero = actual > 0

    mape = np.nan

    if nonzero.any():
        mape = np.mean(
            absolute_error[nonzero] / actual[nonzero]
        ) * 100

    return {
        "Records": len(actual),
        "MAE_EUR": mean_absolute_error(actual, predicted),
        "RMSE_EUR": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
        "R2": (
            r2_score(actual, predicted)
            if len(actual) > 1 else np.nan
        ),
        "MAPE_PERCENT": mape
    }


def predict_eur(model, data):

    predicted_log = model.predict(data[FEATURES])

    predicted_log = np.clip(
        predicted_log,
        0,
        25
    )

    return np.expm1(predicted_log)


# =========================================================
# 4. IDENTIFY KNOWN AND UNSEEN PLAYERS
# =========================================================

print("\n" + "=" * 70)
print("PLAYER GENERALIZATION TEST")
print("=" * 70)

# Players known before 2025
known_before_2025 = set(
    pd.concat([train, validation])["player_id"].unique()
)

test = test.copy()

test["Player_Group"] = np.where(
    test["player_id"].isin(known_before_2025),
    "Known Players",
    "Unseen Players"
)

# Players known before 2026
known_before_2026 = set(
    pd.concat([train, validation, test])["player_id"].unique()
)

holdout = holdout.copy()

holdout["Player_Group"] = np.where(
    holdout["player_id"].isin(known_before_2026),
    "Known Players",
    "Unseen Players"
)

# =========================================================
# 5. EVALUATE 2025 GROUPS
# =========================================================

test_predictions = predict_eur(
    model_2025,
    test
)

test["Predicted_Value"] = test_predictions

test_results = []

for group_name, group in test.groupby("Player_Group"):

    predictions = group["Predicted_Value"].values

    actual = group[TARGET].values

    baseline = group["previous_market_value"].values

    model_metrics = evaluate(actual, predictions)
    baseline_metrics = evaluate(actual, baseline)

    test_results.append({
        "Period": "2025",
        "Player_Group": group_name,
        "Model_MAE": model_metrics["MAE_EUR"],
        "Baseline_MAE": baseline_metrics["MAE_EUR"],
        "Improvement_Percent": (
            (baseline_metrics["MAE_EUR"] -
             model_metrics["MAE_EUR"]) /
            baseline_metrics["MAE_EUR"] * 100
            if baseline_metrics["MAE_EUR"] > 0 else np.nan
        ),
        "Records": len(group),
        "Unique_Players": group["player_id"].nunique()
    })

# =========================================================
# 6. EVALUATE 2026 GROUPS
# =========================================================

holdout_predictions = predict_eur(
    model_2026,
    holdout
)

holdout["Predicted_Value"] = holdout_predictions

for group_name, group in holdout.groupby("Player_Group"):

    predictions = group["Predicted_Value"].values

    actual = group[TARGET].values

    baseline = group["previous_market_value"].values

    model_metrics = evaluate(actual, predictions)
    baseline_metrics = evaluate(actual, baseline)

    test_results.append({
        "Period": "2026",
        "Player_Group": group_name,
        "Model_MAE": model_metrics["MAE_EUR"],
        "Baseline_MAE": baseline_metrics["MAE_EUR"],
        "Improvement_Percent": (
            (baseline_metrics["MAE_EUR"] -
             model_metrics["MAE_EUR"]) /
            baseline_metrics["MAE_EUR"] * 100
            if baseline_metrics["MAE_EUR"] > 0 else np.nan
        ),
        "Records": len(group),
        "Unique_Players": group["player_id"].nunique()
    })

generalization_report = pd.DataFrame(test_results)

print("\nGeneralization Results:")
print(generalization_report.to_string(index=False))

generalization_report.to_csv(
    OUTPUT_DIR / "generalization_report.csv",
    index=False
)

# =========================================================
# 7. TEMPORAL LEAKAGE AUDIT
# =========================================================

print("\n" + "=" * 70)
print("TEMPORAL LEAKAGE AUDIT")
print("=" * 70)

feature_audit = []

for feature in FEATURES:

    feature_audit.append({
        "Feature": feature,
        "Used_In_Model": True,
        "Temporal_Review": (
            "Derived from previous valuations"
            if feature in [
                "previous_market_value",
                "previous_value_change_pct",
                "days_since_previous_valuation"
            ]
            else (
                "Calculated using valuation date and date of birth"
                if feature == "age"
                else "Known calendar information"
            )
        )
    })

excluded_columns = [
    "player_id",
    "date",
    "market_value_in_eur",
    "target_log",
    "current_club_id",
    "player_club_domestic_competition_id",
    "position",
    "sub_position",
    "foot",
    "height_in_cm"
]

for feature in excluded_columns:

    feature_audit.append({
        "Feature": feature,
        "Used_In_Model": False,
        "Temporal_Review": (
            "Target or identifier"
            if feature in [
                "market_value_in_eur",
                "target_log",
                "player_id"
            ]
            else "Excluded from model predictors"
        )
    })

feature_audit_df = pd.DataFrame(feature_audit)

feature_audit_df.to_csv(
    OUTPUT_DIR / "temporal_feature_audit.csv",
    index=False
)

print("\nFeature audit:")
print(feature_audit_df.to_string(index=False))

# =========================================================
# 8. DATA CONSISTENCY CHECKS
# =========================================================

print("\n" + "=" * 70)
print("DATA CONSISTENCY CHECKS")
print("=" * 70)

checks = []

for name, data in [
    ("Training", train),
    ("Validation", validation),
    ("2025 Test", test),
    ("2026 Holdout", holdout)
]:

    checks.append({
        "Dataset": name,
        "Duplicate_Player_Date": data.duplicated(
            subset=["player_id", "date"]
        ).sum(),
        "Missing_Model_Features": data[FEATURES].isnull().sum().sum(),
        "Negative_Targets": (data[TARGET] < 0).sum(),
        "Negative_Previous_Values": (
            data["previous_market_value"] < 0
        ).sum()
    })

checks_df = pd.DataFrame(checks)

print(checks_df.to_string(index=False))

checks_df.to_csv(
    OUTPUT_DIR / "data_consistency_report.csv",
    index=False
)

# =========================================================
# 9. SAVE GROUP PREDICTIONS
# =========================================================

test.to_csv(
    OUTPUT_DIR / "2025_group_predictions.csv",
    index=False
)

holdout.to_csv(
    OUTPUT_DIR / "2026_group_predictions.csv",
    index=False
)

# =========================================================
# 10. FINAL SUMMARY
# =========================================================

print("\n" + "=" * 70)
print("FINAL AUDIT COMPLETED")
print("=" * 70)

print("\nSaved files:")

for file in sorted(OUTPUT_DIR.glob("*.csv")):
    print("-", file)

print("\n" + "=" * 70)
print("ALL AUDIT TASKS COMPLETED")
print("=" * 70)
