
from pathlib import Path
import pandas as pd

# ==========================================
# 1. PROJECT PATHS
# ==========================================

DATA_DIR = Path(
    r"C:\Users\7oka4\.cache\kagglehub\datasets\davidcariboo\player-scores\versions\679"
)

PROJECT_DIR = Path(
    r"F:\New folder\football-market-value-prediction"
)

OUTPUT_DIR = PROJECT_DIR / "cleaned_data"
REPORT_DIR = PROJECT_DIR / "reports"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

CHUNK_SIZE = 100000


# ==========================================
# 2. COLUMNS TO CONVERT
# ==========================================

INTEGER_COLUMNS = {
    "game_lineups.csv": ["number"],
    "game_events.csv": [
        "player_assist_id",
        "player_in_id"
    ]
}

STRING_COLUMNS = {
    "games.csv": [
        "home_club_formation",
        "away_club_formation"
    ],
    "national_teams.csv": [
        "coach_name"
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
# 3. CLEANING FUNCTION
# ==========================================

def clean_chunk(df, filename):

    log = []

    # --------------------------------------
    # INTEGER CONVERSION
    # --------------------------------------

    for column in INTEGER_COLUMNS.get(filename, []):

        original = df[column].copy()

        normalized = (
            original.astype("string")
            .str.strip()
            .replace({
                "": pd.NA,
                "-": pd.NA
            })
        )

        converted = pd.to_numeric(
            normalized,
            errors="coerce"
        )

        invalid = normalized.notna() & converted.isna()

        if invalid.any():

            examples = original[invalid].head(10).tolist()

            raise ValueError(
                f"Invalid integer values in {filename}.{column}: {examples}"
            )

        fractional = (
            converted.notna()
            & (converted % 1 != 0)
        )

        if fractional.any():

            raise ValueError(
                f"Non-integer numeric values in {filename}.{column}"
            )

        df[column] = converted.astype("Int64")

        log.append({
            "File": filename,
            "Column": column,
            "Conversion": "Nullable Integer",
            "Rows_Checked": len(df),
            "Missing_After": int(df[column].isna().sum())
        })

    # --------------------------------------
    # STRING CONVERSION
    # --------------------------------------

    for column in STRING_COLUMNS.get(filename, []):

        df[column] = df[column].astype("string")

        log.append({
            "File": filename,
            "Column": column,
            "Conversion": "String",
            "Rows_Checked": len(df),
            "Missing_After": int(df[column].isna().sum())
        })

    # --------------------------------------
    # DATE CONVERSION
    # --------------------------------------

    for column in DATE_COLUMNS.get(filename, []):

        original = df[column].copy()

        nonblank = (
            original.notna()
            & original.astype("string").str.strip().ne("")
        )

        converted = pd.to_datetime(
            original,
            format="mixed",
            errors="coerce"
        )

        invalid = nonblank & converted.isna()

        if invalid.any():

            examples = original[invalid].head(10).tolist()

            raise ValueError(
                f"Invalid dates in {filename}.{column}: {examples}"
            )

        df[column] = converted

        log.append({
            "File": filename,
            "Column": column,
            "Conversion": "Datetime",
            "Rows_Checked": len(df),
            "Missing_After": int(df[column].isna().sum())
        })

    return df, log


# ==========================================
# 4. PROCESS ALL CSV FILES
# ==========================================

all_logs = []

csv_files = sorted(DATA_DIR.glob("*.csv"))

if not csv_files:
    raise FileNotFoundError(
        f"No CSV files found in: {DATA_DIR}"
    )

print("=" * 60)
print("STARTING DATA TYPE CONVERSION")
print("=" * 60)

for file_path in csv_files:

    filename = file_path.name

    print(f"\nProcessing: {filename}")

    output_file = OUTPUT_DIR / filename

    if output_file.exists():
        output_file.unlink()

    first_chunk = True
    total_rows = 0

    for chunk in pd.read_csv(
        file_path,
        chunksize=CHUNK_SIZE,
        low_memory=False
    ):

        cleaned_chunk, chunk_logs = clean_chunk(
            chunk,
            filename
        )

        cleaned_chunk.to_csv(
            output_file,
            index=False,
            mode="w" if first_chunk else "a",
            header=first_chunk
        )

        first_chunk = False

        total_rows += len(cleaned_chunk)

        all_logs.extend(chunk_logs)

        print(
            f"Processed rows: {total_rows:,}",
            end="\r"
        )

    print(f"\nSaved: {output_file}")
    print(f"Total rows: {total_rows:,}")


# ==========================================
# 5. SAVE CLEANING REPORT
# ==========================================

log_df = pd.DataFrame(all_logs)

if not log_df.empty:

    summary_log = (
        log_df.groupby(
            ["File", "Column", "Conversion"],
            as_index=False
        )
        .agg(
            Rows_Checked=("Rows_Checked", "sum"),
            Missing_After=("Missing_After", "sum")
        )
    )

    report_path = (
        REPORT_DIR / "data_types_cleaning_log.xlsx"
    )

    summary_log.to_excel(
        report_path,
        index=False
    )

    print("\nCleaning report saved:")
    print(report_path)


# ==========================================
# 6. FINAL SUMMARY
# ==========================================

print("\n" + "=" * 60)
print("DATA TYPE CONVERSION COMPLETED SUCCESSFULLY")
print("=" * 60)

print(f"Files processed: {len(csv_files)}")
print(f"Output folder: {OUTPUT_DIR}")
print(f"Report folder: {REPORT_DIR}")

print("\nNext step: Validate cleaned files.")
