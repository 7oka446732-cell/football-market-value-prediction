
from pathlib import Path
import pandas as pd

# ==========================================
# 1. PATHS
# ==========================================

PROJECT_DIR = Path(
    r"F:\New folder\football-market-value-prediction"
)

DATA_DIR = PROJECT_DIR / "cleaned_data"
REPORT_DIR = PROJECT_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 100000


# ==========================================
# 2. INVESTIGATION RULES
# ==========================================

# These are investigation rules, not automatic
# deletion or correction rules.

NON_NEGATIVE_COLUMNS = {
    "players.csv": [
        "height_in_cm",
        "market_value_in_eur",
        "highest_market_value_in_eur",
        "international_caps",
        "international_goals"
    ],

    "player_valuations.csv": [
        "market_value_in_eur"
    ],

    "appearances.csv": [
        "goals",
        "assists",
        "yellow_cards",
        "red_cards",
        "minutes_played"
    ],

    "transfers.csv": [
        "market_value_in_eur",
        "transfer_fee"
    ],

    "games.csv": [
        "attendance"
    ],

    "clubs.csv": [
        "total_market_value",
        "average_age",
        "foreigners_percentage"
    ],

    "national_teams.csv": [
        "total_market_value",
        "average_age",
        "foreigners_percentage"
    ]
}

PERCENTAGE_COLUMNS = {
    "clubs.csv": [
        "foreigners_percentage"
    ],

    "national_teams.csv": [
        "foreigners_percentage"
    ]
}

# Height is flagged for review, not automatically
# declared invalid.
HEIGHT_RANGE = (130, 220)


# ==========================================
# 3. HELPER FUNCTION
# ==========================================

def add_result(
    results,
    filename,
    column,
    issue,
    count,
    examples
):

    if count == 0:
        return

    results.append({
        "File": filename,
        "Column": column,
        "Issue": issue,
        "Count": int(count),
        "Examples": str(examples)
    })


# ==========================================
# 4. INVESTIGATE ONE FILE
# ==========================================

def investigate_file(file_path):

    filename = file_path.name

    print(f"\nInvestigating: {filename}")

    results = []

    total_rows = 0

    # Count negative values and unusual ranges
    negative_counts = {}
    negative_examples = {}

    percentage_counts = {}
    percentage_examples = {}

    height_low_count = 0
    height_high_count = 0

    height_low_examples = []
    height_high_examples = []

    future_dob_count = 0
    future_dob_examples = []

    for chunk in pd.read_csv(
        file_path,
        chunksize=CHUNK_SIZE,
        low_memory=False
    ):

        total_rows += len(chunk)

        # ----------------------------------
        # NON-NEGATIVE COLUMNS
        # ----------------------------------

        for column in NON_NEGATIVE_COLUMNS.get(
            filename, []
        ):

            if column not in chunk.columns:
                continue

            values = pd.to_numeric(
                chunk[column],
                errors="coerce"
            )

            invalid = values < 0

            count = int(invalid.sum())

            negative_counts[column] = (
                negative_counts.get(column, 0) + count
            )

            if count > 0:

                examples = (
                    chunk.loc[invalid, column]
                    .head(10)
                    .tolist()
                )

                negative_examples.setdefault(
                    column, []
                )

                remaining = (
                    10 - len(negative_examples[column])
                )

                if remaining > 0:
                    negative_examples[column].extend(
                        examples[:remaining]
                    )

        # ----------------------------------
        # PERCENTAGE COLUMNS
        # ----------------------------------

        for column in PERCENTAGE_COLUMNS.get(
            filename, []
        ):

            if column not in chunk.columns:
                continue

            values = pd.to_numeric(
                chunk[column],
                errors="coerce"
            )

            invalid = (
                (values < 0)
                | (values > 100)
            )

            count = int(invalid.sum())

            percentage_counts[column] = (
                percentage_counts.get(column, 0) + count
            )

            if count > 0:

                examples = (
                    chunk.loc[invalid, column]
                    .head(10)
                    .tolist()
                )

                percentage_examples.setdefault(
                    column, []
                )

                remaining = (
                    10 - len(percentage_examples[column])
                )

                if remaining > 0:
                    percentage_examples[column].extend(
                        examples[:remaining]
                    )

        # ----------------------------------
        # HEIGHT RANGE INVESTIGATION
        # ----------------------------------

        if (
            filename == "players.csv"
            and "height_in_cm" in chunk.columns
        ):

            heights = pd.to_numeric(
                chunk["height_in_cm"],
                errors="coerce"
            )

            low = heights < HEIGHT_RANGE[0]
            high = heights > HEIGHT_RANGE[1]

            height_low_count += int(low.sum())
            height_high_count += int(high.sum())

            if low.any() and len(height_low_examples) < 10:
                height_low_examples.extend(
                    chunk.loc[
                        low, "height_in_cm"
                    ].head(10 - len(height_low_examples)).tolist()
                )

            if high.any() and len(height_high_examples) < 10:
                height_high_examples.extend(
                    chunk.loc[
                        high, "height_in_cm"
                    ].head(10 - len(height_high_examples)).tolist()
                )

        # ----------------------------------
        # FUTURE DATE OF BIRTH
        # ----------------------------------

        if (
            filename == "players.csv"
            and "date_of_birth" in chunk.columns
        ):

            dates = pd.to_datetime(
                chunk["date_of_birth"],
                errors="coerce"
            )

            future = dates > pd.Timestamp.today().normalize()

            future_dob_count += int(future.sum())

            if future.any() and len(future_dob_examples) < 10:
                future_dob_examples.extend(
                    chunk.loc[
                        future, "date_of_birth"
                    ].head(10 - len(future_dob_examples)).tolist()
                )

    # ======================================
    # 5. BUILD FILE RESULTS
    # ======================================

    for column, count in negative_counts.items():

        add_result(
            results,
            filename,
            column,
            "Negative values",
            count,
            negative_examples.get(column, [])
        )

    for column, count in percentage_counts.items():

        add_result(
            results,
            filename,
            column,
            "Percentage outside 0-100",
            count,
            percentage_examples.get(column, [])
        )

    if filename == "players.csv":

        add_result(
            results,
            filename,
            "height_in_cm",
            "Height below 130 cm - review",
            height_low_count,
            height_low_examples
        )

        add_result(
            results,
            filename,
            "height_in_cm",
            "Height above 220 cm - review",
            height_high_count,
            height_high_examples
        )

        add_result(
            results,
            filename,
            "date_of_birth",
            "Future date of birth",
            future_dob_count,
            future_dob_examples
        )

    print(f"Rows investigated: {total_rows:,}")

    if not results:
        print("No suspicious values found in tested rules.")

    return results


# ==========================================
# 6. PROCESS ALL FILES
# ==========================================

print("=" * 60)
print("STARTING INVALID VALUES INVESTIGATION")
print("=" * 60)

all_results = []

csv_files = sorted(DATA_DIR.glob("*.csv"))

if not csv_files:
    raise FileNotFoundError(
        f"No CSV files found in {DATA_DIR}"
    )

for file_path in csv_files:

    file_results = investigate_file(file_path)

    all_results.extend(file_results)


# ==========================================
# 7. SAVE REPORT
# ==========================================

report_path = (
    REPORT_DIR / "invalid_values_investigation.xlsx"
)

results_df = pd.DataFrame(
    all_results,
    columns=[
        "File",
        "Column",
        "Issue",
        "Count",
        "Examples"
    ]
)

with pd.ExcelWriter(report_path) as writer:

    results_df.to_excel(
        writer,
        sheet_name="Suspicious Values",
        index=False
    )

    if not results_df.empty:

        summary = (
            results_df.groupby(
                ["File", "Issue"],
                as_index=False
            )["Count"]
            .sum()
        )

    else:

        summary = pd.DataFrame(
            columns=["File", "Issue", "Count"]
        )

    summary.to_excel(
        writer,
        sheet_name="Summary",
        index=False
    )


# ==========================================
# 8. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 60)
print("INVESTIGATION COMPLETED")
print("=" * 60)

print(f"Files investigated: {len(csv_files)}")
print(f"Suspicious cases found: {len(results_df)}")

print("\nReport saved:")
print(report_path)

if results_df.empty:
    print("\nNo suspicious values found under the tested rules.")
else:
    print("\nSuspicious values:")
    print(results_df.to_string(index=False))

print("\nIMPORTANT:")
print("No original or cleaned data was modified.")
print("No rows were deleted.")
