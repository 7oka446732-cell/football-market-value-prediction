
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

REPORT_DIR = PROJECT_DIR / "reports"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = REPORT_DIR / "missing_values_report.xlsx"

# ==========================================
# 2. CSV FILES
# ==========================================

csv_files = sorted(DATA_DIR.glob("*.csv"))

if not csv_files:
    raise FileNotFoundError("No CSV files found in DATA_DIR")

details = []
summary = []

# ==========================================
# 3. ANALYZE EACH FILE
# ==========================================

for file_path in csv_files:

    print(f"\nAnalyzing: {file_path.name}")

    missing_counts = {}
    total_rows = 0

    # Read a sample to inspect column names and inferred types
    sample = pd.read_csv(file_path, nrows=1000)

    columns = sample.columns.tolist()
    data_types = sample.dtypes.astype(str).to_dict()

    for column in columns:
        missing_counts[column] = 0

    # Read the file in chunks to reduce memory usage
    for chunk in pd.read_csv(
        file_path,
        chunksize=100000,
        low_memory=False
    ):

        total_rows += len(chunk)

        chunk_missing = chunk.isna().sum()

        for column, count in chunk_missing.items():
            missing_counts[column] += int(count)

    # ======================================
    # 4. COLUMN-LEVEL RESULTS
    # ======================================

    for column in columns:

        missing = missing_counts[column]
        present = total_rows - missing

        percentage = (
            (missing / total_rows) * 100
            if total_rows > 0 else 0
        )

        details.append({
            "Table": file_path.stem,
            "Column": column,
            "Data_Type_Sample": data_types.get(column, "Unknown"),
            "Total_Rows": total_rows,
            "Missing_Values": missing,
            "Present_Values": present,
            "Missing_Percentage": round(percentage, 2)
        })

    # ======================================
    # 5. TABLE-LEVEL SUMMARY
    # ======================================

    total_missing = sum(missing_counts.values())
    total_cells = total_rows * len(columns)

    missing_percentage = (
        (total_missing / total_cells) * 100
        if total_cells > 0 else 0
    )

    summary.append({
        "Table": file_path.stem,
        "Rows": total_rows,
        "Columns": len(columns),
        "Total_Cells": total_cells,
        "Missing_Cells": total_missing,
        "Missing_Percentage": round(missing_percentage, 2)
    })

    print(f"Rows: {total_rows:,}")
    print(f"Columns: {len(columns)}")
    print(f"Missing cells: {total_missing:,}")
    print(f"Missing percentage: {missing_percentage:.2f}%")

# ==========================================
# 6. CREATE DATAFRAMES
# ==========================================

details_df = pd.DataFrame(details)
summary_df = pd.DataFrame(summary)

high_missing_df = details_df[
    details_df["Missing_Percentage"] >= 50
].copy()

# ==========================================
# 7. SAVE EXCEL REPORT
# ==========================================

with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:

    summary_df.to_excel(
        writer,
        sheet_name="Table Summary",
        index=False
    )

    details_df.to_excel(
        writer,
        sheet_name="Column Details",
        index=False
    )

    high_missing_df.to_excel(
        writer,
        sheet_name="High Missing Columns",
        index=False
    )

# ==========================================
# 8. FINAL OUTPUT
# ==========================================

print("\n" + "=" * 50)
print("MISSING VALUES ANALYSIS COMPLETED")
print("=" * 50)

print(f"Tables analyzed: {len(csv_files)}")
print(f"Columns analyzed: {len(details_df)}")
print(f"Report saved to:\n{OUTPUT_FILE}")

print("\nTABLE SUMMARY:")
print(summary_df.to_string(index=False))
