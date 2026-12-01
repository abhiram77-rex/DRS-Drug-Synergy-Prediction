# 1. Create simple dictionaries for our known genes and pathways
LINCS_GENE_MAP = {
    "5720": "VCP",
    "823": "CANX",
    "28514": "CASZ1"
}

KEGG_PATHWAY_MAP = {
    "VCP": "Protein homeostasis",
    "CANX": "Endoplasmic reticulum stress",
    "CASZ1": "Tumor suppression"
}

def append_biological_context(shap_dataframe):
    # 2. Make empty arrays to hold our new data
    gene_symbols = []
    biological_pathways = []
    
    # 3. Use a standard loop to go through each row of the model's output
    for index, row in shap_dataframe.iterrows():
        feature_id = str(row['gene_id'])
        
        # 4. Explicit if-else to find the Gene Name
        if feature_id in LINCS_GENE_MAP:
            symbol = LINCS_GENE_MAP[feature_id]
        else:
            symbol = "Unknown Gene"
            
        gene_symbols.append(symbol)
        
        # 5. Explicit if-else to find the Biological Pathway
        if symbol in KEGG_PATHWAY_MAP:
            pathway = KEGG_PATHWAY_MAP[symbol]
        else:
            pathway = "Unmapped Pathway"
            
        biological_pathways.append(pathway)
        
    # 6. Attach our filled arrays to the dataframe as new columns
    shap_dataframe['gene_symbol'] = gene_symbols
    shap_dataframe['biological_pathway'] = biological_pathways
    
    return shap_dataframe