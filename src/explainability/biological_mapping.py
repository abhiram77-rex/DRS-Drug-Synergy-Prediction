import os
import pandas as pd

# 1. Resolve the path to the LINCS gene info file from the project root
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(os.path.dirname(CURRENT_DIR))
LINCS_GENE_FILE = os.path.join(
    PROJECT_ROOT, "data", "raw", "LINCS", "GSE92742_Broad_LINCS_gene_info.txt"
)

# 2. Load all 12,328 Entrez Gene IDs, Gene Symbols, and Functional Titles
LINCS_GENE_MAP = {}
LINCS_TITLE_MAP = {}

if os.path.exists(LINCS_GENE_FILE):
    gene_df = pd.read_csv(LINCS_GENE_FILE, sep="\t", dtype=str)
    for index, row in gene_df.iterrows():
        gene_id = str(row["pr_gene_id"]).strip()
        gene_symbol = str(row["pr_gene_symbol"]).strip()
        LINCS_GENE_MAP[gene_id] = gene_symbol

        if "pr_gene_title" in gene_df.columns:
            gene_title = str(row["pr_gene_title"]).strip()
            if gene_title != "" and gene_title.lower() != "nan":
                LINCS_TITLE_MAP[gene_id] = gene_title

# 3. Curated KEGG Biological Pathway mappings for oncology and drug synergy drivers
KEGG_PATHWAY_MAP = {
    "VCP": "Protein Processing in Endoplasmic Reticulum (ERAD)",
    "CANX": "Protein Processing in Endoplasmic Reticulum",
    "CASZ1": "Transcriptional Regulation & Tumor Suppression",
    "EIF4G1": "mTOR & Translational Initiation Signaling",
    "RBM39": "Spliceosome & mRNA Processing",
    "KPNA6": "Nucleocytoplasmic Transport",
    "CDH2": "Cell Adhesion Molecules & EMT Signaling",
    "STXBP1": "Vesicular Transport & Exocytosis",
    "ZBTB16": "Transcriptional Misregulation in Cancer",
    "TP53": "p53 Signaling & Cell Cycle Arrest",
    "MDM2": "p53 Signaling & Ubiquitin Proteolysis",
    "CDKN1A": "p53 Signaling & Cell Cycle Arrest",
    "RB1": "Cell Cycle Regulation",
    "CCND1": "Cell Cycle & PI3K-Akt Signaling",
    "CDK2": "Cell Cycle Regulation",
    "CDK4": "Cell Cycle Regulation",
    "CDK6": "Cell Cycle Regulation",
    "MYC": "MAPK & Transcriptional Misregulation in Cancer",
    "EGFR": "EGFR Tyrosine Kinase & MAPK Signaling",
    "ERBB2": "ErbB & PI3K-Akt Signaling Pathway",
    "MET": "RTK & Ras-MAPK Signaling Pathway",
    "ALK": "RTK & PI3K-Akt Signaling Pathway",
    "KDR": "VEGF & Angiogenesis Signaling Pathway",
    "FLT1": "VEGF & Angiogenesis Signaling Pathway",
    "VEGFA": "VEGF & Angiogenesis Signaling Pathway",
    "ABL1": "Chronic Myeloid Leukemia & Cell Adhesion Signaling",
    "SRC": "Focal Adhesion & ErbB Signaling Pathway",
    "KIT": "PI3K-Akt & Hematopoietic Cell Lineage",
    "BRAF": "MAPK / ERK Signaling Pathway",
    "KRAS": "Ras-MAPK Signaling Pathway",
    "MAPK1": "MAPK / ERK Signaling Pathway",
    "MAPK3": "MAPK / ERK Signaling Pathway",
    "PIK3CA": "PI3K-Akt-mTOR Signaling Pathway",
    "AKT1": "PI3K-Akt-mTOR Signaling Pathway",
    "MTOR": "mTOR Signaling & Autophagy",
    "PTEN": "PI3K-Akt-mTOR Signaling Pathway",
    "GSK3B": "PI3K-Akt & Wnt Signaling Pathway",
    "FOXO3": "FoxO & PI3K-Akt Signaling Pathway",
    "BCL2": "Apoptosis & Mitochondrial Survival Pathway",
    "BCL2L1": "Apoptosis & Mitochondrial Survival Pathway",
    "MCL1": "Apoptosis & Mitochondrial Survival Pathway",
    "CASP3": "Apoptosis Execution Pathway",
    "CASP8": "Extrinsic Apoptosis Pathway",
    "CASP9": "Intrinsic Apoptosis Pathway",
    "HDAC1": "Chromatin Remodeling & Epigenetic Regulation",
    "HDAC2": "Chromatin Remodeling & Epigenetic Regulation",
    "HDAC3": "Chromatin Remodeling & Epigenetic Regulation",
    "HDAC6": "Chromatin Remodeling & Aggresome Pathway",
    "PSMB1": "Proteasome & Protein Degradation",
    "PSMB2": "Proteasome & Protein Degradation",
    "PSMB5": "Proteasome & Protein Degradation",
    "HSP90AA1": "Protein Processing in Endoplasmic Reticulum",
    "HSPA1A": "Protein Processing & Stress Response",
    "DDIT3": "Endoplasmic Reticulum Stress & Unfolded Protein Response",
    "ATF4": "Endoplasmic Reticulum Stress & Unfolded Protein Response",
    "XBP1": "Endoplasmic Reticulum Stress & Unfolded Protein Response",
    "ERN1": "Endoplasmic Reticulum Stress & Unfolded Protein Response",
    "STAT3": "JAK-STAT Signaling Pathway",
    "JAK1": "JAK-STAT Signaling Pathway",
    "JAK2": "JAK-STAT Signaling Pathway",
    "NFKB1": "NF-kappa B Survival Signaling Pathway",
    "RELA": "NF-kappa B Survival Signaling Pathway",
    "HIF1A": "HIF-1 Hypoxia Signaling Pathway",
    "BRCA1": "Homologous Recombination & DNA Repair",
    "BRCA2": "Homologous Recombination & DNA Repair",
    "PARP1": "Base Excision Repair & DNA Damage Response",
    "ATM": "DNA Damage Response & Cell Cycle Checkpoint",
    "ATR": "DNA Damage Response & Cell Cycle Checkpoint",
    "CHEK1": "Cell Cycle Checkpoint & DNA Repair",
    "TOP2A": "DNA Replication & Chromosome Segregation",
    "TUBB": "Microtubule Dynamics & Mitotic Spindle",
    "CTNNB1": "Wnt / Beta-Catenin Signaling Pathway",
    "NOTCH1": "Notch Signaling Pathway",
    "TGFB1": "TGF-Beta Signaling Pathway",
    "SMAD4": "TGF-Beta Signaling Pathway"
}


def append_biological_context(shap_dataframe):
    # 4. Create empty arrays to store mapped gene symbols and pathways
    gene_symbols = []
    biological_pathways = []

    # 5. Iterate through each SHAP feature row and map Entrez ID -> Symbol -> Pathway
    for index, row in shap_dataframe.iterrows():
        feature_id = str(row["gene_id"]).strip()

        if feature_id in LINCS_GENE_MAP:
            symbol = LINCS_GENE_MAP[feature_id]
        else:
            symbol = "Unknown Gene"

        gene_symbols.append(symbol)

        if symbol in KEGG_PATHWAY_MAP:
            pathway = KEGG_PATHWAY_MAP[symbol]
        else:
            if feature_id in LINCS_TITLE_MAP:
                pathway = "LINCS Function: " + LINCS_TITLE_MAP[feature_id]
            else:
                pathway = "Unmapped Pathway"

        biological_pathways.append(pathway)

    # 6. Attach the mapped columns to the dataframe
    shap_dataframe["gene_symbol"] = gene_symbols
    shap_dataframe["biological_pathway"] = biological_pathways

    return shap_dataframe