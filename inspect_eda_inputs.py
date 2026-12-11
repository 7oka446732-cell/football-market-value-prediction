
import pandas as pd
from pathlib import Path

DATA_DIR = Path("cleaned_data")

files = {
    "players": DATA_DIR / "players.csv",
    "player_valuations": DATA_DIR / "player_valuations.csv"
}

print("=" * 70)
print("PERSON 3 - EDA INPUT INSPECTION")
print("=" * 70)

for table_name, file_path in files.items():

    print(f"\n{'=' * 70}")
    print(f"TABLE: {table_name.upper()}")
    print("=" * 70)

    if not file_path.exists():
        print(f"ERROR: File not found: {file_path}")
        continue

    df = pd.read_csv(file_path, low_memory=False)

    print(f"\nRows: {df.shape[0]:,}")
    print(f"Columns: {df.shape[1]}")

    print("\nCOLUMN NAMES:")
    for column in df.columns:
        print(f"- {column}")

    print("\nDATA TYPES:")
    print(df.dtypes.to_string())

    print("\nMISSING VALUES:")
    missing = df.isnull().sum()
    missing = missing[missing > 0]

    if missing.empty:
        print("No missing values.")
    else:
        print(missing.to_string())

    print("\nFIRST 5 ROWS:")
    print(df.head().to_string())

print("\n" + "=" * 70)
print("INSPECTION COMPLETED")
print("=" * 70)
