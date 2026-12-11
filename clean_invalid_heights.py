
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

INPUT_FILE = DATA_DIR / "players.csv"
OUTPUT_FILE = DATA_DIR / "players.csv"

BACKUP_FILE = REPORT_DIR / "players_before_height_cleaning.csv"

CHUNK_SIZE = 100000


# ==========================================
# 2. BACKUP ORIGINAL CLEANED FILE
# ==========================================

print("Creating backup...")

if not BACKUP_FILE.exists():
    import shutil
    shutil.copy2(INPUT_FILE, BACKUP_FILE)

print("Backup saved:", BACKUP_FILE)


# ==========================================
# 3. PROCESS FILE IN CHUNKS
# ==========================================

temp_file = DATA_DIR / "players_temp.csv"

if temp_file.exists():
    temp_file.unlink()

first_chunk = True
total_rows = 0
corrected_rows = 0
corrected_examples = []

for chunk in pd.read_csv(
    INPUT_FILE,
    chunksize=CHUNK_SIZE,
    low_memory=False
):

    chunk["height_in_cm"] = pd.to_numeric(
        chunk["height_in_cm"],
        errors="coerce"
    )

    invalid = (
        chunk["height_in_cm"].notna()
        & (
            (chunk["height_in_cm"] < 130)
            | (chunk["height_in_cm"] > 220)
        )
    )

    corrected_rows += int(invalid.sum())

    if invalid.any() and len(corrected_examples) < 20:
        examples = chunk.loc[
            invalid,
            ["player_id", "name", "height_in_cm"]
        ].head(20 - len(corrected_examples))

        corrected_examples.extend(
            examples.to_dict("records")
        )

    # Mark suspicious heights as missing.
    chunk.loc[invalid, "height_in_cm"] = pd.NA

    chunk.to_csv(
        temp_file,
        index=False,
        mode="w" if first_chunk else "a",
        header=first_chunk
    )

    first_chunk = False
    total_rows += len(chunk)

    print(
        f"Processed rows: {total_rows:,}",
        end="\r"
    )


# ==========================================
# 4. REPLACE CLEANED FILE
# ==========================================

if total_rows == 0:
    raise ValueError("No rows were processed.")

temp_file.replace(OUTPUT_FILE)


# ==========================================
# 5. SAVE CLEANING LOG
# ==========================================

log = pd.DataFrame([{
    "File": "players.csv",
    "Column": "height_in_cm",
    "Issue": "Implausible height values",
    "Rows_Affected": corrected_rows,
    "Action": "Replaced with missing values",
    "Reason": "Values outside investigation range 130-220 cm",
    "Rows_Preserved": total_rows
}])

log_file = REPORT_DIR / "invalid_values_cleaning_log.xlsx"

log.to_excel(
    log_file,
    index=False
)


# ==========================================
# 6. FINAL SUMMARY
# ==========================================

print("\n\n" + "=" * 60)
print("HEIGHT CLEANING COMPLETED")
print("=" * 60)

print("Total rows preserved:", f"{total_rows:,}")
print("Invalid heights corrected:", corrected_rows)
print("Players deleted: 0")

print("\nCleaning log saved:")
print(log_file)

print("\nExamples of corrected records:")

for example in corrected_examples:
    print(example)

print("\nBackup available:")
print(BACKUP_FILE)
