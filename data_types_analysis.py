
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

results = []

for file_path in sorted(DATA_DIR.glob("*.csv")):

    print(f"\nAnalyzing: {file_path.name}")

    # Inspect the complete CSV in chunks
    for chunk in pd.read_csv(
        file_path,
        chunksize=100000,
        low_memory=False
    ):

        for column in chunk.columns:

            results.append({
                "Table": file_path.stem,
                "Column": column,
                "Detected_Type": str(chunk[column].dtype),
                "Missing_Values": int(chunk[column].isna().sum()),
                "Non_Missing_Values": int(chunk[column].notna().sum())
            })

# Aggregate results across chunks
df = pd.DataFrame(results)

report = (
    df.groupby(["Table", "Column"], as_index=False)
    .agg(
        Detected_Types=(
            "Detected_Type",
            lambda x: ", ".join(sorted(set(x)))
        ),
        Missing_Values=("Missing_Values", "sum"),
        Non_Missing_Values=("Non_Missing_Values", "sum")
    )
)

output_file = REPORT_DIR / "data_types_report.xlsx"

report.to_excel(output_file, index=False)

print("\n=== DATA TYPES ANALYSIS COMPLETED ===")
print(report.to_string(index=False))
print("\nReport saved to:")
print(output_file)
