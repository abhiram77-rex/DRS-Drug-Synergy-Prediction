from pathlib import Path
import pandas as pd

# Project directory
PROJECT_DIR = Path(__file__).resolve().parent.parent

# Extracted expression file
FILE_PATH = (
    PROJECT_DIR
    / "data"
    / "processed"
    / "lincs_selected_expression.csv"
)

# Check whether the file exists
if not FILE_PATH.exists():
    raise FileNotFoundError(f"File not found: {FILE_PATH}")

print("Loading extracted expression data...")

df = pd.read_csv(FILE_PATH, index_col=0)

print("\n--- DATASET VERIFICATION ---")

print("Dataset shape:", df.shape)
print("Number of genes:", df.index.nunique())
print("Number of signatures:", df.columns.nunique())

print("\nFirst five genes:")
print(df.head())

print("\nMissing values:", df.isna().sum().sum())

print("\nFile verification completed!")