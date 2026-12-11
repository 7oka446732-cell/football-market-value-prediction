
from pathlib import Path
import pandas as pd

project_dir = Path(
    r"F:\New folder\football-market-value-prediction"
)

report_path = (
    project_dir / "reports" / "missing_values_report.xlsx"
)

df = pd.read_excel(
    report_path,
    sheet_name="Column Details"
)

# Keep only columns that contain missing values
missing_columns = df[
    df["Missing_Values"] > 0
].copy()

# Sort by table and missing percentage
missing_columns = missing_columns.sort_values(
    ["Table", "Missing_Percentage"],
    ascending=[True, False]
)

# Save a separate detailed report
output_path = (
    project_dir / "reports" / "missing_columns_only.xlsx"
)

missing_columns.to_excel(
    output_path,
    index=False
)

print("\n=== COLUMNS WITH MISSING VALUES ===")

print(
    missing_columns.to_string(index=False)
)

print("\nTotal columns with missing values:",
      len(missing_columns))

print("\nReport saved to:")
print(output_path)
