
from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(
    r"F:\New folder\football-market-value-prediction"
)

DATA_FILE = PROJECT_DIR / "cleaned_data" / "players.csv"

OUTPUT_DIR = PROJECT_DIR / "reports"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading suspicious player records...")

players = pd.read_csv(DATA_FILE)

players["height_in_cm"] = pd.to_numeric(
    players["height_in_cm"],
    errors="coerce"
)

suspicious = players[
    players["height_in_cm"] < 130
].copy()

columns_to_show = [
    "player_id",
    "name",
    "date_of_birth",
    "height_in_cm",
    "position",
    "sub_position",
    "current_club_name",
    "current_club_id"
]

available_columns = [
    column
    for column in columns_to_show
    if column in suspicious.columns
]

result = suspicious[available_columns].sort_values(
    "height_in_cm"
)

print("\nSuspicious Height Records")
print("=" * 70)

print(result.to_string(index=False))

output_file = (
    OUTPUT_DIR / "suspicious_heights_review.xlsx"
)

result.to_excel(
    output_file,
    index=False
)

print("\nReport saved:")
print(output_file)

print("\nTotal suspicious records:", len(result))

print("\nIMPORTANT:")
print("No data was modified.")
print("No players were deleted.")
