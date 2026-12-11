
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

print("=" * 70)
print("STARTING MODEL BUILDING")
print("=" * 70)

# =========================================================
# 1. PATHS
# =========================================================

DATA_DIR = Path("reports/prepared")
OUTPUT_DIR = Path("reports/models")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# =========================================================
# 2. LOAD DATA
# =========================================================

train = pd.read_csv(DATA_DIR / "train.csv")
validation = pd.read_csv(DATA_DIR / "validation.csv")
test = pd.read_csv(DATA_DIR / "test.csv")

print("\nDatasets loaded successfully")
print("Training:", train.shape)
print("Validation:", validation.shape)
print("Testing:", test.shape)

# =========================================================
# 3. SELECT FEATURES
# =========================================================

numeric_features = [
    "age",
    "year",
    "month",
    "previous_market_value",
    "previous_value_change_pct",
    "days_since_previous_valuation"
]

categorical_features = []

feature_columns = numeric_features + categorical_features

target = "target_log"

X_train = train[feature_columns]
y_train = train[target]

X_validation = validation[feature_columns]
y_validation = validation[target]

X_test = test[feature_columns]
y_test = test[target]

# Actual market values
y_validation_eur = validation["market_value_in_eur"]
y_test_eur = test["market_value_in_eur"]

# =========================================================
# 4. PREPROCESSING
# =========================================================

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features)
    ]
)

# =========================================================
# 5. DEFINE MODELS
# =========================================================

models = {
    "Ridge Regression": Ridge(alpha=10.0),

    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        max_depth=18,
        min_samples_leaf=5,
        max_features=1.0,
        n_jobs=-1,
        random_state=42
    )
}

# =========================================================
# 6. BASELINE MODEL
# =========================================================

print("\n" + "=" * 70)
print("BASELINE MODEL")
print("=" * 70)

baseline_predictions = validation["previous_market_value"].values

baseline_mae = mean_absolute_error(
    y_validation_eur,
    baseline_predictions
)

baseline_rmse = np.sqrt(
    mean_squared_error(
        y_validation_eur,
        baseline_predictions
    )
)

print(f"Baseline MAE: {baseline_mae:,.2f} EUR")
print(f"Baseline RMSE: {baseline_rmse:,.2f} EUR")

# =========================================================
# 7. TRAIN AND EVALUATE MODELS
# =========================================================

results = []
trained_models = {}

for model_name, model in models.items():

    print("\n" + "=" * 70)
    print(f"TRAINING: {model_name}")
    print("=" * 70)

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    pipeline.fit(X_train, y_train)

    # Predict log values
    validation_log_predictions = pipeline.predict(
        X_validation
    )

    # Convert predictions back to EUR
    validation_predictions = np.expm1(
        validation_log_predictions
    )

    validation_predictions = np.maximum(
        validation_predictions, 0
    )

    mae = mean_absolute_error(
        y_validation_eur,
        validation_predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_validation_eur,
            validation_predictions
        )
    )

    r2 = r2_score(
        y_validation_eur,
        validation_predictions
    )

    log_mae = mean_absolute_error(
        y_validation,
        validation_log_predictions
    )

    print(f"Validation MAE: {mae:,.2f} EUR")
    print(f"Validation RMSE: {rmse:,.2f} EUR")
    print(f"Validation R2: {r2:.4f}")
    print(f"Validation Log MAE: {log_mae:.4f}")

    results.append({
        "Model": model_name,
        "MAE_EUR": mae,
        "RMSE_EUR": rmse,
        "R2": r2,
        "Log_MAE": log_mae
    })

    trained_models[model_name] = pipeline

# =========================================================
# 8. COMPARE MODELS
# =========================================================

results_df = pd.DataFrame(results)

baseline_row = pd.DataFrame([{
    "Model": "Baseline - Previous Value",
    "MAE_EUR": baseline_mae,
    "RMSE_EUR": baseline_rmse,
    "R2": np.nan,
    "Log_MAE": np.nan
}])

comparison = pd.concat(
    [baseline_row, results_df],
    ignore_index=True
)

comparison = comparison.sort_values(
    "MAE_EUR"
)

comparison.to_csv(
    OUTPUT_DIR / "model_comparison.csv",
    index=False
)

print("\n" + "=" * 70)
print("VALIDATION MODEL COMPARISON")
print("=" * 70)

print(comparison.to_string(index=False))

# Select the best ML model based on validation MAE
best_model_name = results_df.sort_values(
    "MAE_EUR"
).iloc[0]["Model"]

print(f"\nSelected model: {best_model_name}")

# =========================================================
# 9. FINAL TRAINING
# =========================================================

print("\n" + "=" * 70)
print("FINAL MODEL TRAINING")
print("=" * 70)

# Refit selected model using Training + Validation
train_validation = pd.concat(
    [train, validation],
    ignore_index=True
)

X_train_final = train_validation[feature_columns]
y_train_final = train_validation[target]

best_model = trained_models[best_model_name]

best_model.fit(
    X_train_final,
    y_train_final
)

# =========================================================
# 10. FINAL TEST EVALUATION
# =========================================================

print("\n" + "=" * 70)
print("FINAL TEST EVALUATION")
print("=" * 70)

test_log_predictions = best_model.predict(X_test)

test_predictions = np.expm1(
    test_log_predictions
)

test_predictions = np.maximum(
    test_predictions, 0
)

test_mae = mean_absolute_error(
    y_test_eur,
    test_predictions
)

test_rmse = np.sqrt(
    mean_squared_error(
        y_test_eur,
        test_predictions
    )
)

test_r2 = r2_score(
    y_test_eur,
    test_predictions
)

test_log_mae = mean_absolute_error(
    y_test,
    test_log_predictions
)

print(f"Best Model: {best_model_name}")
print(f"Test MAE: {test_mae:,.2f} EUR")
print(f"Test RMSE: {test_rmse:,.2f} EUR")
print(f"Test R2: {test_r2:.4f}")
print(f"Test Log MAE: {test_log_mae:.4f}")

# Compare with baseline on test data
test_baseline_predictions = test[
    "previous_market_value"
].values

test_baseline_mae = mean_absolute_error(
    y_test_eur,
    test_baseline_predictions
)

print(
    f"Test Baseline MAE: {test_baseline_mae:,.2f} EUR"
)

# =========================================================
# 11. SAVE TEST PREDICTIONS
# =========================================================

predictions_df = pd.DataFrame({
    "player_id": test["player_id"],
    "date": test["date"],
    "actual_market_value": y_test_eur,
    "predicted_market_value": test_predictions,
    "previous_market_value": test_baseline_predictions
})

predictions_df.to_csv(
    OUTPUT_DIR / "test_predictions.csv",
    index=False
)

# =========================================================
# 12. SAVE FINAL MODEL
# =========================================================

joblib.dump(
    best_model,
    OUTPUT_DIR / "best_market_value_model.pkl"
)

# Save final metrics
pd.DataFrame([{
    "Best_Model": best_model_name,
    "Test_MAE_EUR": test_mae,
    "Test_RMSE_EUR": test_rmse,
    "Test_R2": test_r2,
    "Test_Log_MAE": test_log_mae,
    "Baseline_Test_MAE_EUR": test_baseline_mae
}]).to_csv(
    OUTPUT_DIR / "final_model_metrics.csv",
    index=False
)

print("\nSaved files:")

for file in sorted(OUTPUT_DIR.glob("*")):
    print("-", file)

print("\n" + "=" * 70)
print("MODEL BUILDING COMPLETED")
print("=" * 70)
