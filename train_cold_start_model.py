
import pandas as pd
import numpy as np
import joblib

from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("=" * 75)
print("STARTING TRUE COLD-START MODEL")
print("=" * 75)

# =========================================================
# 1. PATHS AND CONFIGURATION
# =========================================================

PLAYERS_PATH = Path("cleaned_data/players.csv")
VALUATIONS_PATH = Path("cleaned_data/player_valuations.csv")

OUTPUT_DIR = Path("reports/cold_start_model")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "market_value_in_eur"

CORE_NUMERIC = [
    "age",
    "year",
    "month"
]

EXTENDED_NUMERIC = [
    "age",
    "year",
    "month",
    "height_in_cm"
]

EXTENDED_CATEGORICAL = [
    "position",
    "sub_position",
    "foot"
]

# =========================================================
# 2. LOAD DATA
# =========================================================

print("\nLoading players and valuations...")

players = pd.read_csv(PLAYERS_PATH)

valuations = pd.read_csv(
    VALUATIONS_PATH,
    usecols=[
        "player_id",
        "date",
        TARGET
    ]
)

print("Players:", players.shape)
print("Valuations:", valuations.shape)

# =========================================================
# 3. CHECK REQUIRED COLUMNS
# =========================================================

required_player_columns = [
    "player_id",
    "date_of_birth",
    "position",
    "sub_position",
    "foot",
    "height_in_cm"
]

missing_columns = [
    column
    for column in required_player_columns
    if column not in players.columns
]

if missing_columns:
    raise ValueError(
        f"Missing columns in players.csv: {missing_columns}"
    )

# =========================================================
# 4. CLEAN BASIC DATA
# =========================================================

print("\nPreparing data...")

valuations["date"] = pd.to_datetime(
    valuations["date"],
    errors="coerce"
)

players["date_of_birth"] = pd.to_datetime(
    players["date_of_birth"],
    errors="coerce"
)

valuations[TARGET] = pd.to_numeric(
    valuations[TARGET],
    errors="coerce"
)

players["height_in_cm"] = pd.to_numeric(
    players["height_in_cm"],
    errors="coerce"
)

valuations = valuations.dropna(
    subset=["player_id", "date", TARGET]
)

valuations = valuations[
    valuations[TARGET] >= 0
].copy()

# Remove duplicate player/date records if any exist.
valuations = valuations.drop_duplicates(
    subset=["player_id", "date"],
    keep="first"
)

# =========================================================
# 5. IDENTIFY FIRST VALUATION FOR EACH PLAYER
# =========================================================

print("\nIdentifying first valuation for every player...")

valuations = valuations.sort_values(
    ["player_id", "date"]
)

first_valuations = (
    valuations
    .groupby("player_id", as_index=False)
    .first()
)

print(
    "Players with first valuation:",
    len(first_valuations)
)

# =========================================================
# 6. MERGE PLAYER FEATURES
# =========================================================

print("\nMerging player information...")

player_features = players[
    [
        "player_id",
        "date_of_birth",
        "position",
        "sub_position",
        "foot",
        "height_in_cm"
    ]
].copy()

player_features = player_features.drop_duplicates(
    subset=["player_id"],
    keep="first"
)

data = first_valuations.merge(
    player_features,
    on="player_id",
    how="left",
    validate="one_to_one"
)

# =========================================================
# 7. FEATURE ENGINEERING
# =========================================================

print("\nCreating features...")

data["age"] = (
    (data["date"] - data["date_of_birth"]).dt.days
    / 365.25
)

data["year"] = data["date"].dt.year

data["month"] = data["date"].dt.month

# Keep plausible ages only.
# Missing ages are retained and imputed by the pipeline.
invalid_age = (
    data["age"].notna()
    & ~data["age"].between(15, 50)
)

print("Records with implausible age:", invalid_age.sum())

data.loc[invalid_age, "age"] = np.nan

data = data.replace(
    [np.inf, -np.inf],
    np.nan
)

print("Prepared dataset:", data.shape)

# =========================================================
# 8. CHRONOLOGICAL PLAYER-LEVEL SPLIT
# =========================================================

print("\nCreating chronological first-valuation cohorts...")

data["first_valuation_year"] = data["date"].dt.year

train = data[
    data["date"] < "2024-01-01"
].copy()

validation = data[
    (data["date"] >= "2024-01-01")
    & (data["date"] < "2025-01-01")
].copy()

test = data[
    (data["date"] >= "2025-01-01")
    & (data["date"] < "2026-01-01")
].copy()

holdout = data[
    (data["date"] >= "2026-01-01")
    & (data["date"] < "2027-01-01")
].copy()

print("\nDataset split:")
print("Training:", train.shape)
print("Validation:", validation.shape)
print("Testing:", test.shape)
print("2026 Holdout:", holdout.shape)

# Each player should appear only once because we use
# their first valuation only.
for name, split in [
    ("Training", train),
    ("Validation", validation),
    ("Testing", test),
    ("2026 Holdout", holdout)
]:

    print(
        f"{name} unique players:",
        split["player_id"].nunique()
    )

# =========================================================
# 9. VERIFY PLAYER SEPARATION
# =========================================================

print("\nChecking player overlap...")

train_ids = set(train["player_id"])
validation_ids = set(validation["player_id"])
test_ids = set(test["player_id"])
holdout_ids = set(holdout["player_id"])

overlap_results = {
    "Train_Validation_Overlap": len(
        train_ids.intersection(validation_ids)
    ),
    "Train_Test_Overlap": len(
        train_ids.intersection(test_ids)
    ),
    "Train_Holdout_Overlap": len(
        train_ids.intersection(holdout_ids)
    ),
    "Validation_Test_Overlap": len(
        validation_ids.intersection(test_ids)
    ),
    "Validation_Holdout_Overlap": len(
        validation_ids.intersection(holdout_ids)
    ),
    "Test_Holdout_Overlap": len(
        test_ids.intersection(holdout_ids)
    )
}

for name, value in overlap_results.items():
    print(f"{name}: {value}")

if any(value != 0 for value in overlap_results.values()):
    raise ValueError(
        "Player overlap detected between first-valuation cohorts."
    )

# =========================================================
# 10. BUILD MODEL PIPELINE
# =========================================================

def build_model(numeric_features, categorical_features=None):

    if categorical_features is None:
        categorical_features = []

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median"))
        ]
    )

    transformers = [
        (
            "numeric",
            numeric_pipeline,
            numeric_features
        )
    ]

    if categorical_features:

        categorical_pipeline = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(strategy="most_frequent")
                ),
                (
                    "onehot",
                    OneHotEncoder(handle_unknown="ignore")
                )
            ]
        )

        transformers.append(
            (
                "categorical",
                categorical_pipeline,
                categorical_features
            )
        )

    preprocessor = ColumnTransformer(
        transformers=transformers
    )

    model = RandomForestRegressor(
        n_estimators=250,
        max_depth=18,
        min_samples_leaf=3,
        max_features=0.8,
        random_state=42,
        n_jobs=-1
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model)
        ]
    )

    return pipeline


# =========================================================
# 11. METRICS FUNCTION
# =========================================================

def evaluate_model(actual, predicted, baseline):

    actual = np.asarray(actual)
    predicted = np.asarray(predicted)
    baseline = np.asarray(baseline)

    model_mae = mean_absolute_error(
        actual,
        predicted
    )

    baseline_mae = mean_absolute_error(
        actual,
        baseline
    )

    model_rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    baseline_rmse = np.sqrt(
        mean_squared_error(actual, baseline)
    )

    improvement = np.nan

    if baseline_mae > 0:

        improvement = (
            (baseline_mae - model_mae)
            / baseline_mae
        ) * 100

    return {
        "Records": len(actual),
        "Model_MAE": model_mae,
        "Baseline_MAE": baseline_mae,
        "MAE_Improvement_Percent": improvement,
        "Model_RMSE": model_rmse,
        "Baseline_RMSE": baseline_rmse,
        "R2": (
            r2_score(actual, predicted)
            if len(actual) > 1 else np.nan
        )
    }


def predict_eur(model, split, features):

    prediction_log = model.predict(
        split[features]
    )

    prediction_log = np.clip(
        prediction_log,
        0,
        25
    )

    return np.expm1(prediction_log)


# =========================================================
# 12. DEFINE MODEL FEATURES
# =========================================================

CORE_FEATURES = CORE_NUMERIC

EXTENDED_FEATURES = (
    EXTENDED_NUMERIC
    + EXTENDED_CATEGORICAL
)

# =========================================================
# 13. TRAIN CORE MODEL
# =========================================================

print("\n" + "=" * 75)
print("TRAINING CORE COLD-START MODEL")
print("=" * 75)

if len(train) == 0 or len(validation) == 0:
    raise ValueError(
        "Training or validation dataset is empty."
    )

core_model = build_model(
    numeric_features=CORE_NUMERIC
)

core_model.fit(
    train[CORE_FEATURES],
    np.log1p(train[TARGET])
)

core_validation_predictions = predict_eur(
    core_model,
    validation,
    CORE_FEATURES
)

# =========================================================
# 14. TRAIN EXTENDED MODEL
# =========================================================

print("\n" + "=" * 75)
print("TRAINING EXTENDED COLD-START MODEL")
print("=" * 75)

extended_model = build_model(
    numeric_features=EXTENDED_NUMERIC,
    categorical_features=EXTENDED_CATEGORICAL
)

extended_model.fit(
    train[EXTENDED_FEATURES],
    np.log1p(train[TARGET])
)

extended_validation_predictions = predict_eur(
    extended_model,
    validation,
    EXTENDED_FEATURES
)

# =========================================================
# 15. VALIDATION COMPARISON
# =========================================================

print("\n" + "=" * 75)
print("VALIDATION MODEL COMPARISON")
print("=" * 75)

validation_baseline = np.full(
    len(validation),
    train[TARGET].median()
)

core_metrics = evaluate_model(
    validation[TARGET],
    core_validation_predictions,
    validation_baseline
)

extended_metrics = evaluate_model(
    validation[TARGET],
    extended_validation_predictions,
    validation_baseline
)

validation_results = pd.DataFrame([
    {
        "Model": "Core Model",
        **core_metrics
    },
    {
        "Model": "Extended Model",
        **extended_metrics
    }
])

print(validation_results.to_string(index=False))

validation_results.to_csv(
    OUTPUT_DIR / "validation_comparison.csv",
    index=False
)

# =========================================================
# 16. SELECT MODEL USING VALIDATION MAE
# =========================================================

if (
    extended_metrics["Model_MAE"]
    < core_metrics["Model_MAE"]
):

    selected_model_name = "Extended Model"
    selected_features = EXTENDED_FEATURES

    print("\nSelected model: Extended Model")

else:

    selected_model_name = "Core Model"
    selected_features = CORE_FEATURES

    print("\nSelected model: Core Model")

# =========================================================
# 17. FINAL 2025 MODEL
# =========================================================

print("\n" + "=" * 75)
print("FINAL 2025 COLD-START MODEL")
print("=" * 75)

train_2025 = pd.concat(
    [train, validation],
    ignore_index=True
)

final_model_2025 = build_model(
    numeric_features=(
        EXTENDED_NUMERIC
        if selected_model_name == "Extended Model"
        else CORE_NUMERIC
    ),
    categorical_features=(
        EXTENDED_CATEGORICAL
        if selected_model_name == "Extended Model"
        else []
    )
)

final_model_2025.fit(
    train_2025[selected_features],
    np.log1p(train_2025[TARGET])
)

test_predictions = predict_eur(
    final_model_2025,
    test,
    selected_features
)

test_baseline = np.full(
    len(test),
    train_2025[TARGET].median()
)

test_metrics = evaluate_model(
    test[TARGET],
    test_predictions,
    test_baseline
)

print("\n2025 Test Results:")
for key, value in test_metrics.items():
    print(f"{key}: {value}")

# =========================================================
# 18. FINAL 2026 HOLDOUT MODEL
# =========================================================

print("\n" + "=" * 75)
print("FINAL 2026 COLD-START MODEL")
print("=" * 75)

train_2026 = pd.concat(
    [train, validation, test],
    ignore_index=True
)

final_model_2026 = build_model(
    numeric_features=(
        EXTENDED_NUMERIC
        if selected_model_name == "Extended Model"
        else CORE_NUMERIC
    ),
    categorical_features=(
        EXTENDED_CATEGORICAL
        if selected_model_name == "Extended Model"
        else []
    )
)

final_model_2026.fit(
    train_2026[selected_features],
    np.log1p(train_2026[TARGET])
)

holdout_predictions = predict_eur(
    final_model_2026,
    holdout,
    selected_features
)

holdout_baseline = np.full(
    len(holdout),
    train_2026[TARGET].median()
)

holdout_metrics = evaluate_model(
    holdout[TARGET],
    holdout_predictions,
    holdout_baseline
)

print("\n2026 Holdout Results:")
for key, value in holdout_metrics.items():
    print(f"{key}: {value}")

# =========================================================
# 19. SAVE PREDICTIONS
# =========================================================

test_output = test[
    [
        "player_id",
        "date",
        TARGET,
        "age",
        "position",
        "sub_position",
        "foot",
        "height_in_cm"
    ]
].copy()

test_output["Predicted_Value"] = test_predictions

test_output["Baseline_Prediction"] = (
    train_2025[TARGET].median()
)

test_output.to_csv(
    OUTPUT_DIR / "cold_start_2025_predictions.csv",
    index=False
)

holdout_output = holdout[
    [
        "player_id",
        "date",
        TARGET,
        "age",
        "position",
        "sub_position",
        "foot",
        "height_in_cm"
    ]
].copy()

holdout_output["Predicted_Value"] = holdout_predictions

holdout_output["Baseline_Prediction"] = (
    train_2026[TARGET].median()
)

holdout_output.to_csv(
    OUTPUT_DIR / "cold_start_2026_predictions.csv",
    index=False
)

# =========================================================
# 20. SAVE MODEL METRICS
# =========================================================

final_metrics = pd.DataFrame([
    {
        "Period": "2025 Test",
        "Selected_Model": selected_model_name,
        **test_metrics
    },
    {
        "Period": "2026 Holdout",
        "Selected_Model": selected_model_name,
        **holdout_metrics
    }
])

final_metrics.to_csv(
    OUTPUT_DIR / "final_cold_start_metrics.csv",
    index=False
)

# =========================================================
# 21. SAVE MODELS
# =========================================================

joblib.dump(
    final_model_2025,
    OUTPUT_DIR / "cold_start_model_2025.pkl"
)

joblib.dump(
    final_model_2026,
    OUTPUT_DIR / "cold_start_model_2026.pkl"
)

# =========================================================
# 22. FEATURE AVAILABILITY AUDIT
# =========================================================

feature_audit = pd.DataFrame([
    {
        "Feature": "age",
        "Used": True,
        "Availability": "Derivable from date of birth and prediction date"
    },
    {
        "Feature": "year",
        "Used": True,
        "Availability": "Known at prediction time"
    },
    {
        "Feature": "month",
        "Used": True,
        "Availability": "Known at prediction time"
    },
    {
        "Feature": "height_in_cm",
        "Used": selected_model_name == "Extended Model",
        "Availability": "Current profile value; historical availability unverified"
    },
    {
        "Feature": "position",
        "Used": selected_model_name == "Extended Model",
        "Availability": "Current profile value; historical availability unverified"
    },
    {
        "Feature": "sub_position",
        "Used": selected_model_name == "Extended Model",
        "Availability": "Current profile value; historical availability unverified"
    },
    {
        "Feature": "foot",
        "Used": selected_model_name == "Extended Model",
        "Availability": "Current profile value; historical availability unverified"
    },
    {
        "Feature": "previous_market_value",
        "Used": False,
        "Availability": "Excluded to simulate cold-start prediction"
    }
])

feature_audit.to_csv(
    OUTPUT_DIR / "feature_availability_audit.csv",
    index=False
)

# =========================================================
# 23. FINAL SUMMARY
# =========================================================

print("\n" + "=" * 75)
print("COLD-START MODELING COMPLETED")
print("=" * 75)

print("Selected model:", selected_model_name)

print("\nTraining records:", len(train))
print("Validation records:", len(validation))
print("2025 test records:", len(test))
print("2026 holdout records:", len(holdout))

print("\nSaved files:")

for file in sorted(OUTPUT_DIR.iterdir()):
    print("-", file)

print("\n" + "=" * 75)
print("ALL TASKS COMPLETED SUCCESSFULLY")
print("=" * 75)
