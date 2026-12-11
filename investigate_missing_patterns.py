
from pathlib import Path
import pandas as pd

DATA_DIR = Path(
    r"C:\Users\7oka4\.cache\kagglehub\datasets\davidcariboo\player-scores\versions\679"
)

PROJECT_DIR = Path(
    r"F:\New folder\football-market-value-prediction"
)

REPORT_DIR = PROJECT_DIR / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# 1. GAME EVENTS ANALYSIS
# ==========================================

print("\n=== GAME EVENTS MISSING PATTERNS ===")

event_results = []

for chunk in pd.read_csv(
    DATA_DIR / "game_events.csv",
    usecols=["type", "player_in_id", "player_assist_id"],
    chunksize=100000,
    low_memory=False
):

    grouped = chunk.groupby("type", dropna=False).agg(
        Total_Events=("type", "size"),
        Missing_Player_In=("player_in_id", lambda x: x.isna().sum()),
        Missing_Player_Assist=("player_assist_id", lambda x: x.isna().sum())
    ).reset_index()

    event_results.append(grouped)

events_df = (
    pd.concat(event_results)
    .groupby("type", dropna=False)
    .sum(numeric_only=True)
    .reset_index()
)

for column in [
    "Missing_Player_In",
    "Missing_Player_Assist"
]:
    events_df[column + "_Percentage"] = (
        events_df[column] / events_df["Total_Events"] * 100
    ).round(2)

# ==========================================
# 2. PLAYERS ANALYSIS
# ==========================================

print("\n=== PLAYERS MISSING PATTERNS ===")

players = pd.read_csv(
    DATA_DIR / "players.csv",
    usecols=[
        "player_id",
        "current_national_team_id",
        "international_caps",
        "international_goals",
        "market_value_in_eur",
        "highest_market_value_in_eur"
    ],
    low_memory=False
)

players_patterns = pd.DataFrame([
    {
        "Pattern": "All three international fields missing",
        "Count": (
            players[
                [
                    "current_national_team_id",
                    "international_caps",
                    "international_goals"
                ]
            ].isna().all(axis=1).sum()
        )
    },
    {
        "Pattern": "Caps and goals both missing",
        "Count": (
            players[
                ["international_caps", "international_goals"]
            ].isna().all(axis=1).sum()
        )
    },
    {
        "Pattern": "Market value missing",
        "Count": players["market_value_in_eur"].isna().sum()
    },
    {
        "Pattern": "Both market values missing",
        "Count": players[
            [
                "market_value_in_eur",
                "highest_market_value_in_eur"
            ]
        ].isna().all(axis=1).sum()
    }
])

# ==========================================
# 3. PLAYER VALUATIONS ANALYSIS
# ==========================================

print("\n=== PLAYER VALUATIONS MISSING PATTERNS ===")

valuations = pd.read_csv(
    DATA_DIR / "player_valuations.csv",
    usecols=[
        "player_id",
        "date",
        "market_value_in_eur",
        "current_club_id",
        "player_club_domestic_competition_id"
    ],
    low_memory=False
)

valuation_patterns = pd.DataFrame([
    {
        "Pattern": "Competition ID missing",
        "Count": valuations[
            "player_club_domestic_competition_id"
        ].isna().sum()
    },
    {
        "Pattern": "Club ID missing",
        "Count": valuations["current_club_id"].isna().sum()
    },
    {
        "Pattern": "Both club and competition missing",
        "Count": valuations[
            [
                "current_club_id",
                "player_club_domestic_competition_id"
            ]
        ].isna().all(axis=1).sum()
    },
    {
        "Pattern": "Market value missing",
        "Count": valuations["market_value_in_eur"].isna().sum()
    }
])

# ==========================================
# 4. SAVE REPORT
# ==========================================

output_file = REPORT_DIR / "missing_patterns_report.xlsx"

with pd.ExcelWriter(output_file, engine="openpyxl") as writer:

    events_df.to_excel(
        writer,
        sheet_name="Game Events",
        index=False
    )

    players_patterns.to_excel(
        writer,
        sheet_name="Players",
        index=False
    )

    valuation_patterns.to_excel(
        writer,
        sheet_name="Valuations",
        index=False
    )

print("\n=== RESULTS ===")

print("\nGAME EVENTS:")
print(events_df.to_string(index=False))

print("\nPLAYERS:")
print(players_patterns.to_string(index=False))

print("\nPLAYER VALUATIONS:")
print(valuation_patterns.to_string(index=False))

print("\nReport saved to:")
print(output_file)
