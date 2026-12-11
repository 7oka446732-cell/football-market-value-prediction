
from pathlib import Path
import pandas as pd

DATA_DIR = Path(
    r"C:\Users\7oka4\.cache\kagglehub\datasets\davidcariboo\player-scores\versions\679"
)

# Columns that need investigation
checks = {
    "game_lineups.csv": ["number"],
    "games.csv": [
        "home_club_formation",
        "away_club_formation",
        "date"
    ],
    "national_teams.csv": ["coach_name"],
    "game_events.csv": [
        "player_assist_id",
        "player_in_id"
    ],
    "players.csv": [
        "date_of_birth",
        "contract_expiration_date"
    ],
    "player_valuations.csv": ["date"]
}

all_results = []

for filename, columns in checks.items():

    print(f"\n{'=' * 60}")
    print(f"TABLE: {filename}")
    print("=" * 60)

    file_path = DATA_DIR / filename

    counts = {column: {} for column in columns}
    total_rows = 0

    for chunk in pd.read_csv(
        file_path,
        usecols=columns,
        dtype=str,
        chunksize=100000,
        keep_default_na=False
    ):

        total_rows += len(chunk)

        for column in columns:

            values = chunk[column].str.strip()

            for value, count in values.value_counts().items():
                counts[column][value] = (
                    counts[column].get(value, 0) + int(count)
                )

    for column in columns:

        print(f"\nCOLUMN: {column}")

        value_counts = counts[column]

        blank_count = value_counts.get("", 0)

        nonblank = {
            value: count
            for value, count in value_counts.items()
            if value != ""
        }

        print("Blank values:", blank_count)
        print("Distinct nonblank values:", len(nonblank))

        print("Most common values:")

        for value, count in sorted(
            nonblank.items(),
            key=lambda item: item[1],
            reverse=True
        )[:15]:

            print(f"  {value!r}: {count:,}")

        all_results.append({
            "Table": filename,
            "Column": column,
            "Rows": total_rows,
            "Blank_Values": blank_count,
            "Distinct_Nonblank_Values": len(nonblank),
            "Sample_Values": " | ".join(
                list(nonblank.keys())[:15]
            )
        })

output_file = (
    DATA_DIR.parent.parent.parent.parent
    / "type_investigation_report.xlsx"
)

# Save report inside the project instead
output_file = Path(
    r"F:\New folder\football-market-value-prediction\reports"
) / "type_investigation_report.xlsx"

pd.DataFrame(all_results).to_excel(
    output_file,
    index=False
)

print("\nInvestigation completed.")
print("Report saved to:", output_file)
