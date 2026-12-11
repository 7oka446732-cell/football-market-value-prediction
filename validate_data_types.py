
from pathlib import Path
import pandas as pd

# ==========================================
# 1. PATHS
# ==========================================

DATA_DIR = Path(
    r"C:\Users\7oka4\.cache\kagglehub\datasets\davidcariboo\player-scores\versions\679"
)

PROJECT_DIR = Path(
    r"F:\New folder\football-market-value-prediction"
)

CLEANED_DIR = PROJECT_DIR / "cleaned_data"
REPORT_DIR = PROJECT_DIR / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 100000


# ==========================================
# 2. CONVERSION CONFIGURATION
# ==========================================

INTEGER_COLUMNS = {
    "game_lineups.csv": ["number"],
    "game_events.csv": [
        "player_assist_id",
        "player_in_id"
    ]
}

DATE_COLUMNS = {
    "appearances.csv": ["date"],
    "game_events.csv": ["date"],
    "game_lineups.csv": ["date"],
    "games.csv": ["date"],
    "players.csv": [
        "date_of_birth",
        "contract_expiration_date"
    ],
    "player_valuations.csv": ["date"]
}


# ==========================================
# 3. VALIDATION FUNCTION
# ==========================================

def validate_file(file_path):

    filename = file_path.name
    original_file = DATA_DIR / filename
    cleaned_file = CLEANED_DIR / filename

    print(f"\nValidating: {filename}")

    if not original_file.exists():
        return {
            "File": filename,
            "Status": "FAIL",
            "Problem": "Original file missing"
        }

    if not cleaned_file.exists():
        return {
            "File": filename,
            "Status": "FAIL",
            "Problem": "Cleaned file missing"
        }

    # Check column names
    original_columns = list(
        pd.read_csv(original_file, nrows=0).columns
    )

    cleaned_columns = list(
        pd.read_csv(cleaned_file, nrows=0).columns
    )

    if original_columns != cleaned_columns:
        return {
            "File": filename,
            "Status": "FAIL",
            "Problem": "Column names or order changed"
        }

    original_rows = 0

    for chunk in pd.read_csv(
        original_file,
        chunksize=CHUNK_SIZE,
        low_memory=False
    ):
        original_rows += len(chunk)

    cleaned_rows = 0
    invalid_integer_count = 0
    invalid_date_count = 0

    # Validate cleaned data in chunks
    for chunk in pd.read_csv(
        cleaned_file,
        chunksize=CHUNK_SIZE,
        low_memory=False
    ):

        cleaned_rows += len(chunk)

        # Validate integer columns
        for column in INTEGER_COLUMNS.get(filename, []):

            values = (
                chunk[column]
                .astype("string")
                .str.strip()
            )

            nonblank = (
                values.notna()
                & values.ne("")
            )

            numeric = pd.to_numeric(
                values,
                errors="coerce"
            )

            invalid = nonblank & numeric.isna()

            invalid_integer_count += int(invalid.sum())

            fractional = (
                numeric.notna()
                & (numeric % 1 != 0)
            )

            invalid_integer_count += int(fractional.sum())

        # Validate date columns
        for column in DATE_COLUMNS.get(filename, []):

            values = chunk[column]

            nonblank = (
                values.notna()
                & values.astype("string").str.strip().ne("")
            )

            converted = pd.to_datetime(
                values,
                format="mixed",
                errors="coerce"
            )

            invalid = nonblank & converted.isna()

            invalid_date_count += int(invalid.sum())

    # Final checks
    row_count_match = original_rows == cleaned_rows
    columns_match = original_columns == cleaned_columns
    integers_valid = invalid_integer_count == 0
    dates_valid = invalid_date_count == 0

    passed = (
        row_count_match
        and columns_match
        and integers_valid
        and dates_valid
    )

    status = "PASS" if passed else "FAIL"

    print(f"Original rows: {original_rows:,}")
    print(f"Cleaned rows: {cleaned_rows:,}")
    print(f"Invalid integer values: {invalid_integer_count}")
    print(f"Invalid date values: {invalid_date_count}")
    print(f"Status: {status}")

    return {
        "File": filename,
        "Original_Rows": original_rows,
        "Cleaned_Rows": cleaned_rows,
        "Row_Count_Match": row_count_match,
        "Columns_Match": columns_match,
        "Invalid_Integer_Values": invalid_integer_count,
        "Invalid_Date_Values": invalid_date_count,
        "Status": status
    }


# ==========================================
# 4. VALIDATE ALL FILES
# ==========================================

print("=" * 60)
print("STARTING CLEANED DATA VALIDATION")
print("=" * 60)

original_files = sorted(DATA_DIR.glob("*.csv"))

results = []

for file_path in original_files:
    result = validate_file(file_path)
    results.append(result)


# ==========================================
# 5. SAVE VALIDATION REPORT
# ==========================================

report_df = pd.DataFrame(results)

report_path = REPORT_DIR / "data_types_validation_report.xlsx"

report_df.to_excel(
    report_path,
    index=False
)


# ==========================================
# 6. FINAL SUMMARY
# ==========================================

passed_files = (
    report_df["Status"] == "PASS"
).sum()

failed_files = (
    report_df["Status"] == "FAIL"
).sum()

print("\n" + "=" * 60)
print("VALIDATION SUMMARY")
print("=" * 60)

print(f"Total files: {len(results)}")
print(f"Passed files: {passed_files}")
print(f"Failed files: {failed_files}")

print("\nValidation report saved:")
print(report_path)

if failed_files == 0:
    print("\nALL FILES PASSED VALIDATION!")
else:
    print("\nSOME FILES NEED REVIEW.")
    print(
        report_df[
            report_df["Status"] == "FAIL"
        ].to_string(index=False)
    )
