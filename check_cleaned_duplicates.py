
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
# 2. CHECK PLAYERS DUPLICATES
# ==========================================

file_path = DATA_DIR / "players.csv"

print("=" * 60)
print("CHECKING CLEANED PLAYERS DATA")
print("=" * 60)

seen_ids = set()
seen_hashes = set()

duplicate_ids = 0
exact_duplicates = 0
total_rows = 0

duplicate_id_examples = []
exact_duplicate_examples = []

for chunk in pd.read_csv(
    file_path,
    chunksize=CHUNK_SIZE,
    low_memory=False
):

    total_rows += len(chunk)

    # --------------------------------------
    # CHECK DUPLICATE PLAYER IDs
    # --------------------------------------

    for player_id in chunk["player_id"]:

        if pd.isna(player_id):
            continue

        player_id = int(player_id)

        if player_id in seen_ids:
            duplicate_ids += 1

            if len(duplicate_id_examples) < 10:
                duplicate_id_examples.append(player_id)

        else:
            seen_ids.add(player_id)

    # --------------------------------------
    # CHECK EXACT DUPLICATE ROWS
    # --------------------------------------

    hashes = pd.util.hash_pandas_object(
        chunk,
        index=False
    )

    for row_index, row_hash in enumerate(hashes):

        row_hash = int(row_hash)

        if row_hash in seen_hashes:
            exact_duplicates += 1

            if len(exact_duplicate_examples) < 10:
                exact_duplicate_examples.append(
                    total_rows - len(chunk) + row_index + 1
                )

        else:
            seen_hashes.add(row_hash)


# ==========================================
# 3. SAVE RESULTS
# ==========================================

results = pd.DataFrame([
    {
        "Check": "Duplicate player_id",
        "Count": duplicate_ids,
        "Status": "PASS" if duplicate_ids == 0 else "REVIEW",
        "Examples": str(duplicate_id_examples)
    },
    {
        "Check": "Exact duplicate rows",
        "Count": exact_duplicates,
        "Status": "PASS" if exact_duplicates == 0 else "REVIEW",
        "Examples": str(exact_duplicate_examples)
    }
])

report_path = (
    REPORT_DIR / "cleaned_duplicates_report.xlsx"
)

results.to_excel(
    report_path,
    index=False
)


# ==========================================
# 4. FINAL SUMMARY
# ==========================================

print("\nTotal rows checked:", f"{total_rows:,}")

print("Duplicate player IDs:", duplicate_ids)
print("Exact duplicate rows:", exact_duplicates)

print("\nReport saved:")
print(report_path)

print("\n" + "=" * 60)

if duplicate_ids == 0 and exact_duplicates == 0:
    print("ALL DUPLICATE CHECKS PASSED!")
else:
    print("DUPLICATES FOUND - REVIEW REQUIRED")

print("=" * 60)
