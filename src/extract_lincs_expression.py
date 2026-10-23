from pathlib import Path
import pandas as pd
import numpy as np
import h5py

# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

SIG_IDS_FILE = (
    PROJECT_DIR / "data" / "processed"
    / "needed_lincs_sig_ids.txt"
)

GCTX_FILE = Path(
    r"D:\ps datasets\GSE92742_Broad_LINCS_Level5_COMPZ.MODZ_n473647x12328.gctx"
    r"\GSE92742_Broad_LINCS_Level5_COMPZ.MODZ_n473647x12328.gctx"
)

OUTPUT_DIR = PROJECT_DIR / "data" / "processed"
OUTPUT_FILE = OUTPUT_DIR / "lincs_selected_expression.csv"

# ==========================================
# 2. CHECK FILES
# ==========================================

print("=" * 50)
print("LINCS EXPRESSION EXTRACTION")
print("=" * 50)

if not SIG_IDS_FILE.is_file():
    raise FileNotFoundError(f"Missing signature IDs: {SIG_IDS_FILE}")

if not GCTX_FILE.is_file():
    raise FileNotFoundError(f"Missing GCTX file: {GCTX_FILE}")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================
# 3. LOAD SIGNATURE IDS
# ==========================================

needed_ids = (
    pd.read_csv(SIG_IDS_FILE, header=None)[0]
    .astype(str)
    .tolist()
)

needed_ids = list(dict.fromkeys(needed_ids))

print("Requested signatures:", len(needed_ids))

# ==========================================
# 4. EXTRACT EXPRESSION VALUES
# ==========================================

print("\nOpening LINCS matrix...")

with h5py.File(GCTX_FILE, "r") as f:

    signature_ids = [
        x.decode("utf-8") if isinstance(x, bytes) else str(x)
        for x in f["0/META/COL/id"][:]
    ]

    gene_ids = [
        x.decode("utf-8") if isinstance(x, bytes) else str(x)
        for x in f["0/META/ROW/id"][:]
    ]

    matrix = f["0/DATA/0/matrix"]

    print("Matrix shape:", matrix.shape)
    print("Signature IDs:", len(signature_ids))
    print("Gene IDs:", len(gene_ids))

    # Map signature IDs to their matrix positions
    signature_positions = {
        sig_id: i for i, sig_id in enumerate(signature_ids)
    }

    missing_ids = [
        sig_id for sig_id in needed_ids
        if sig_id not in signature_positions
    ]

    if missing_ids:
        raise ValueError(
            f"{len(missing_ids)} signatures were not found."
        )

    selected_positions = [
        signature_positions[sig_id] for sig_id in needed_ids
    ]

    # Confirm which dimension corresponds to signatures
    if matrix.shape == (len(gene_ids), len(signature_ids)):
        # Genes are rows; signatures are columns
        print("Orientation: genes x signatures")

        expression_data = np.column_stack([
            matrix[:, position]
            for position in selected_positions
        ])

    elif matrix.shape == (len(signature_ids), len(gene_ids)):
        # Signatures are rows; genes are columns
        print("Orientation: signatures x genes")

        expression_data = np.vstack([
            matrix[position, :]
            for position in selected_positions
        ]).T

    else:
        raise ValueError(
            "Matrix dimensions do not match the metadata."
        )

# ==========================================
# 5. CREATE DATAFRAME
# ==========================================

print("\nExtracted array shape:", expression_data.shape)

expression = pd.DataFrame(
    expression_data,
    index=gene_ids,
    columns=needed_ids
)

expression.index.name = "gene_id"

# ==========================================
# 6. SAVE RESULTS
# ==========================================

print("\nSaving extracted expression data...")

expression.to_csv(OUTPUT_FILE)

print("\n" + "=" * 50)
print("EXTRACTION COMPLETED")
print("=" * 50)

print("Genes:", expression.shape[0])
print("Signatures:", expression.shape[1])
print("Saved to:", OUTPUT_FILE)
print(
    "File size (MB):",
    round(OUTPUT_FILE.stat().st_size / (1024 ** 2), 2)
)