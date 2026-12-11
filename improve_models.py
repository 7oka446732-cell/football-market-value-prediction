
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import (
    RandomForestRegressor,
    HistGradientBoostingRegressor
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score
)

print("=" * 70)
print("STARTING MODEL IMPROVEMENT")
print("=" * 70)

# =========================================================
# 1. PATHS
# =========================================================

DATA_DIR = Path("reports/prepared")
OUTPUT_DIR = Path("reports/improvement")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# =========================================================
# 2. LOAD DATA
# =========================================================

train = pd.read_csv(DATA_DIR / "train.csv")
validation = pd.read_csv(DATA_DIR / "validation.csv")
test = pd.read_csv(DATA_DIR / "test.csv")
holdout = pd.read_csv(DATA_DIR / "2026_holdout.csv")

print("\nDatasets loaded successfully")
print("Training:", train.shape)
print("Validation:", validation.shape)
print("Testing:", test.shape)
print("2026 Holdout:", holdout.shape)

# =========================================================
# 3. FEATURES
# =========================================================

features = [
    "age",
    "year",
    "month",
    "previous_market_value",
    "previous_value_change_pct",
    "days_since_previous_valuation"
]

target = "target_log"

def get_X(data):
    return data[features]

def get_y_eur(data):
    return data["market_value_in_eur"]

def predict_eur(model, data):
    predictions_log = model.predict(get_X(data))

    # Prevent overflow and negative predictions.
    predictions_log = np.clip(
        predictions_log,
        0,
        25
    )

    return np.expm1(predictions_log)

# =========================================================
# 4. METRICS
# =========================================================

def calculate_metrics(actual, predicted):

    actual = np.asarray(actual)
    predicted = np.asarray(predicted)

    absolute_errors = np.abs(actual - predicted)

    nonzero_mask = actual > 0

    if nonzero_mask.any():
        mape = np.mean(
            absolute_errors[nonzero_mask] /
            actual[nonzero_mask]
        ) * 100
    else:
        mape = np.nan

    denominator = np.abs(actual) + np.abs(predicted)

    smape_values = np.divide(
        2 * absolute_errors,
        denominator,
        out=np.zeros_like(absolute_errors, dtype=float),
        where=denominator != 0
    )

    return {
        "MAE_EUR": mean_absolute_error(actual, predicted),
        "RMSE_EUR": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
        "Median_AE_EUR": median_absolute_error(
            actual, predicted
        ),
        "R2": r2_score(actual, predicted),
        "MAPE_PERCENT": mape,
        "SMAPE_PERCENT": np.mean(smape_values) * 100
    }

# =========================================================
# 5. BASELINE
# =========================================================

print("\n" + "=" * 70)
print("BASELINE EVALUATION")
print("=" * 70)

baseline_results = []

for name, data in [
    ("Validation", validation),
    ("2025 Test", test),
    ("2026 Holdout", holdout)
]:

    predictions = data["previous_market_value"].values

    metrics = calculate_metrics(
        get_y_eur(data),
        predictions
    )

    metrics["Dataset"] = name
    metrics["Model"] = "Baseline"

    baseline_results.append(metrics)

    print(f"\n{name}")
    for key, value in metrics.items():
        if key not in ["Dataset", "Model"]:
            print(f"{key}: {value:,.4f}")

# =========================================================
# 6. DEFINE MODELS
# =========================================================

models = {
    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        max_depth=18,
        min_samples_leaf=5,
        max_features=1.0,
        n_jobs=-1,
        random_state=42
    ),

    "HistGradientBoosting": HistGradientBoostingRegressor(
        max_iter=200,
        learning_rate=0.08,
        max_leaf_nodes=31,
        min_samples_leaf=30,
        l2_regularization=1.0,
        early_stopping=True,
        random_state=42
    )
}

# =========================================================
# 7. TRAIN AND VALIDATE
# =========================================================

validation_results = []
trained_models = {}

for model_name, model in models.items():

    print("\n" + "=" * 70)
    print(f"TRAINING: {model_name}")
    print("=" * 70)

    pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("model", model)
    ])

    pipeline.fit(
        get_X(train),
        train[target]
    )

    predictions = predict_eur(
        pipeline,
        validation
    )

    metrics = calculate_metrics(
        get_y_eur(validation),
        predictions
    )

    metrics["Model"] = model_name

    validation_results.append(metrics)
    trained_models[model_name] = pipeline

    print("\nValidation Results")

    for key, value in metrics.items():
        if key != "Model":
            print(f"{key}: {value:,.4f}")

# =========================================================
# 8. SELECT BEST MODEL
# =========================================================

validation_comparison = pd.DataFrame(
    validation_results
)

baseline_validation = pd.DataFrame([
    item for item in baseline_results
    if item["Dataset"] == "Validation"
])

validation_comparison = pd.concat(
    [
        baseline_validation.drop(
            columns=["Dataset"]
        ),
        validation_comparison
    ],
    ignore_index=True
)

validation_comparison = validation_comparison.sort_values(
    "MAE_EUR"
)

validation_comparison.to_csv(
    OUTPUT_DIR / "validation_comparison.csv",
    index=False
)

print("\n" + "=" * 70)
print("VALIDATION COMPARISON")
print("=" * 70)

print(validation_comparison.to_string(index=False))

# Select only between ML models.
best_model_name = min(
    validation_results,
    key=lambda result: result["MAE_EUR"]
)["Model"]

print(f"\nSelected model: {best_model_name}")

# =========================================================
# 9. FINAL TRAINING: TRAIN + VALIDATION
# =========================================================

print("\n" + "=" * 70)
print("FINAL TRAINING USING TRAIN + VALIDATION")
print("=" * 70)

train_validation = pd.concat(
    [train, validation],
    ignore_index=True
)

best_model = trained_models[best_model_name]

best_model.fit(
    get_X(train_validation),
    train_validation[target]
)

# =========================================================
# 10. EVALUATE ON 2025 TEST
# =========================================================

print("\n" + "=" * 70)
print("2025 TEST EVALUATION")
print("=" * 70)

test_predictions = predict_eur(
    best_model,
    test
)

test_metrics = calculate_metrics(
    get_y_eur(test),
    test_predictions
)

test_metrics["Dataset"] = "2025 Test"
test_metrics["Model"] = best_model_name

for key, value in test_metrics.items():
    print(f"{key}: {value:,.4f}" if isinstance(
        value, (int, float, np.number)
    ) else f"{key}: {value}")

# Save test predictions
test_output = pd.DataFrame({
    "player_id": test["player_id"],
    "date": test["date"],
    "actual_market_value": get_y_eur(test),
    "predicted_market_value": test_predictions,
    "previous_market_value": test["previous_market_value"]
})

test_output.to_csv(
    OUTPUT_DIR / "improved_test_predictions.csv",
    index=False
)

# =========================================================
# 11. REFIT THROUGH 2025 AND EVALUATE 2026
# =========================================================

print("\n" + "=" * 70)
print("2026 FORWARD HOLDOUT EVALUATION")
print("=" * 70)

train_through_2025 = pd.concat(
    [train, validation, test],
    ignore_index=True
)

holdout_model = trained_models[best_model_name]

holdout_model.fit(
    get_X(train_through_2025),
    train_through_2025[target]
)

holdout_predictions = predict_eur(
    holdout_model,
    holdout
)

holdout_metrics = calculate_metrics(
    get_y_eur(holdout),
    holdout_predictions
)

holdout_metrics["Dataset"] = "2026 Holdout"
holdout_metrics["Model"] = best_model_name

for key, value in holdout_metrics.items():
    print(f"{key}: {value:,.4f}" if isinstance(
        value, (int, float, np.number)
    ) else f"{key}: {value}")

holdout_output = pd.DataFrame({
    "player_id": holdout["player_id"],
    "date": holdout["date"],
    "actual_market_value": get_y_eur(holdout),
    "predicted_market_value": holdout_predictions,
    "previous_market_value": holdout["previous_market_value"]
})

holdout_output.to_csv(
    OUTPUT_DIR / "improved_2026_predictions.csv",
    index=False
)

# =========================================================
# 12. ERROR ANALYSIS BY VALUE CATEGORY
# =========================================================

print("\n" + "=" * 70)
print("ERROR ANALYSIS BY VALUE CATEGORY")
print("=" * 70)

def analyze_categories(actual, predicted):

    result = pd.DataFrame({
        "Actual": np.asarray(actual),
        "Predicted": np.asarray(predicted)
    })

    bins = [-1, 100000, 500000, 2000000, 10000000, np.inf]

    labels = [
        "0 - 100K",
        "100K - 500K",
        "500K - 2M",
        "2M - 10M",
        "Above 10M"
    ]

    result["Value_Category"] = pd.cut(
        result["Actual"],
        bins=bins,
        labels=labels
    )

    result["Absolute_Error"] = np.abs(
        result["Actual"] - result["Predicted"]
    )

    report = result.groupby(
        "Value_Category",
        observed=False
    ).agg(
        Records=("Actual", "count"),
        Mean_Actual_Value=("Actual", "mean"),
        Mean_Predicted_Value=("Predicted", "mean"),
        MAE=("Absolute_Error", "mean")
    ).reset_index()

    return report

category_report = analyze_categories(
    get_y_eur(test),
    test_predictions
)

print(category_report.to_string(index=False))

category_report.to_csv(
    OUTPUT_DIR / "improved_error_by_category.csv",
    index=False
)

# =========================================================
# 13. SAVE METRICS
# =========================================================

all_metrics = pd.DataFrame(
    baseline_results + [
        test_metrics,
        holdout_metrics
    ]
)

all_metrics.to_csv(
    OUTPUT_DIR / "improved_model_metrics.csv",
    index=False
)

# =========================================================
# 14. SAVE MODELS
# =========================================================

joblib.dump(
    best_model,
    OUTPUT_DIR / "best_model_2025_test.pkl"
)

joblib.dump(
    holdout_model,
    OUTPUT_DIR / "best_model_2026_holdout.pkl"
)

# =========================================================
# 15. FINAL SUMMARY
# =========================================================

print("\n" + "=" * 70)
print("MODEL IMPROVEMENT COMPLETED")
print("=" * 70)

print("Selected model:", best_model_name)
print("2025 Test MAE:", f"{test_metrics['MAE_EUR']:,.2f} EUR")
print("2026 Holdout MAE:", f"{holdout_metrics['MAE_EUR']:,.2f} EUR")

print("\nSaved files:")

for file in sorted(OUTPUT_DIR.glob("*")):
    print("-", file)

print("\n" + "=" * 70)
print("ALL TASKS COMPLETED")
print("=" * 70)
