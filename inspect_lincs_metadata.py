import pandas as pd
from pathlib import Path

# Folder containing LINCS metadata
DATA_DIR = Path(r"D:\ps datasets\lincs")

# Load metadata files
sig = pd.read_csv(DATA_DIR / "GSE92742_Broad_LINCS_sig_info.txt", sep="\t", low_memory=False)
pert = pd.read_csv(DATA_DIR / "GSE92742_Broad_LINCS_pert_info.txt", sep="\t", low_memory=False)
cell = pd.read_csv(DATA_DIR / "GSE92742_Broad_LINCS_cell_info.txt", sep="\t", low_memory=False)
gene = pd.read_csv(DATA_DIR / "GSE92742_Broad_LINCS_gene_info.txt", sep="\t", low_memory=False)

# Display metadata information
for name, df in [
    ("Signatures", sig),
    ("Compounds", pert),
    ("Cell lines", cell),
    ("Genes", gene),
]:
    print(f"\n--- {name} ---")
    print("Rows and columns:", df.shape)
    print("Columns:", df.columns.tolist())

print("\nAll LINCS metadata loaded successfully!")
print("\n--- AVAILABLE TREATMENT TIMES ---")
print(sig["pert_time"].value_counts().head(10))

print("\n--- TREATMENT TIME UNITS ---")
print(sig["pert_time_unit"].value_counts())

print("\n--- AVAILABLE DOSE UNITS ---")
print(sig["pert_dose_unit"].value_counts())

print("\n--- EXAMPLE SIGNATURE RECORDS ---")
print(
    sig[
        ["sig_id", "pert_iname", "cell_id",
         "pert_dose", "pert_dose_unit",
         "pert_time", "pert_time_unit"]
    ].head()
)
print("\n--- SIGNATURES AT 24 HOURS AND 10 µM ---")

dose = pd.to_numeric(sig["pert_dose"], errors="coerce")
time = pd.to_numeric(sig["pert_time"], errors="coerce")

selected = sig[
    (time == 24)
    & (sig["pert_time_unit"].astype(str).str.strip() == "h")
    & (dose == 10)
    & (sig["pert_dose_unit"].astype(str).str.strip() == "µM")
]

print("Matching signatures:", len(selected))
print("Unique drugs:", selected["pert_iname"].nunique())
print("Unique cell lines:", selected["cell_id"].nunique())
print("\n--- VERIFY SAVED LINCS SIGNATURE IDS ---")

# Read the previously saved signature IDs
ids_file = Path(
    r"C:\DRS-Drug-Synergy-Prediction\data\processed\needed_lincs_sig_ids.txt"
)

needed_ids = pd.read_csv(ids_file, header=None)[0].astype(str)

# Compare saved IDs with LINCS metadata
available_ids = set(sig["sig_id"].astype(str))
saved_ids = set(needed_ids)

matched_ids = saved_ids & available_ids
missing_ids = saved_ids - available_ids

print("Saved ID rows:", len(needed_ids))
print("Unique saved IDs:", len(saved_ids))
print("IDs found in metadata:", len(matched_ids))
print("IDs missing from metadata:", len(missing_ids))

if missing_ids:
    print("\nExamples of missing IDs:")
    print(list(missing_ids)[:10])
    print("\n--- VALIDATE SELECTED SIGNATURES ---")

# Get the metadata records for our saved signature IDs
selected_metadata = sig[
    sig["sig_id"].astype(str).isin(saved_ids)
].copy()

print("Selected metadata rows:", len(selected_metadata))
print("Unique drugs:", selected_metadata["pert_iname"].nunique())
print("Unique cell lines:", selected_metadata["cell_id"].nunique())

print("\nTreatment times:")
print(selected_metadata["pert_time"].value_counts())

print("\nDose units:")
print(selected_metadata["pert_dose_unit"].value_counts())

print("\nCell lines:")
print(sorted(selected_metadata["cell_id"].dropna().unique()))

print("\nDrugs:")
print(sorted(selected_metadata["pert_iname"].dropna().unique()))