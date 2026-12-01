import streamlit as st
import pandas as pd
import json
from datetime import datetime, timezone

# ==============================================================================
# 1. PAGE CONFIGURATION
# ==============================================================================
st.set_page_config(
    page_title="DRS | Drug Synergy Prediction",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ==============================================================================
# 2. MINIMALIST SCIENTIFIC STYLING (Forced Light Mode & High Contrast)
# ==============================================================================
st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&display=swap');

        /* Global Canvas & Typography */
        html, body, [class*="css"], .stApp {
            background-color: #FFFFFF !important;
            color: #0F172A !important;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
        }
        #MainMenu, footer, header {visibility: hidden;}
        .block-container {
            padding-top: 2.5rem !important;
            padding-bottom: 3.5rem !important;
            padding-left: 4rem !important;
            padding-right: 4rem !important;
            max-width: 1320px !important;
        }

        /* Header & Banners */
        .eyebrow {
            font-size: 0.75rem;
            font-weight: 500;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #0D9488;
            margin-bottom: 0.3rem;
        }
        .main-title {
            font-size: 1.85rem;
            font-weight: 400;
            color: #0F172A;
            margin: 0 0 0.5rem 0;
        }
        .subtitle {
            font-size: 0.95rem;
            font-weight: 300;
            color: #475569;
            line-height: 1.6;
            margin-bottom: 1.5rem;
        }
        .status-banner {
            background-color: #F8FAFC;
            border-left: 3px solid #0D9488;
            padding: 0.85rem 1.25rem;
            border-radius: 6px;
            font-size: 0.85rem;
            color: #334155;
            margin-bottom: 2rem;
        }

        /* Inline Code Pills */
        code {
            background-color: #F1F5F9 !important;
            color: #0F172A !important;
            border: 1px solid #CBD5E1;
            border-radius: 5px;
            padding: 2px 6px;
            font-size: 0.82rem;
            font-weight: 500;
        }

        /* Searchable Dropdowns (Forced Pure White) */
        .stSelectbox label p {
            color: #334155 !important;
            font-weight: 500 !important;
            font-size: 0.85rem !important;
        }
        div[data-baseweb="select"] > div {
            background-color: #FFFFFF !important;
            border: 1px solid #CBD5E1 !important;
            border-radius: 8px !important;
            min-height: 42px;
        }
        div[data-baseweb="select"] > div:hover {
            border-color: #94A3B8 !important;
        }
        div[data-baseweb="select"] span,
        div[data-baseweb="select"] div,
        div[data-baseweb="select"] input {
            color: #0F172A !important;
            font-weight: 400 !important;
        }
        div[data-baseweb="select"] svg {
            fill: #475569 !important;
        }

        /* Dropdown Menu List */
        ul[data-baseweb="menu"] {
            background-color: #FFFFFF !important;
            border: 1px solid #CBD5E1 !important;
        }
        ul[data-baseweb="menu"] li {
            background-color: #FFFFFF !important;
            color: #0F172A !important;
        }
        ul[data-baseweb="menu"] li:hover {
            background-color: #F1F5F9 !important;
        }

        /* Primary Button (Predict) */
        .stButton > button {
            background-color: #0F172A !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 8px !important;
            font-weight: 500 !important;
            min-height: 42px;
            padding: 0.55rem 1.25rem !important;
        }
        .stButton > button p {
            color: #FFFFFF !important;
        }
        .stButton > button:hover {
            background-color: #1E293B !important;
        }

        /* Secondary Download Button */
        div.stDownloadButton > button {
            background-color: #FFFFFF !important;
            color: #0F172A !important;
            border: 1px solid #CBD5E1 !important;
            border-radius: 8px !important;
            font-weight: 500 !important;
            padding: 0.5rem 1.15rem !important;
        }
        div.stDownloadButton > button p {
            color: #0F172A !important;
        }
        div.stDownloadButton > button:hover {
            background-color: #F8FAFC !important;
            border-color: #94A3B8 !important;
        }

        /* Alert / Info / Warning Boxes */
        div[data-testid="stAlert"] {
            background-color: #F0FDFA !important;
            border: 1px solid #99F6E4 !important;
            border-radius: 8px !important;
            color: #0F172A !important;
        }
        div[data-testid="stAlert"] p {
            color: #0F172A !important;
        }

        /* Tabs */
        button[data-baseweb="tab"] p {
            color: #64748B !important;
            font-weight: 500 !important;
        }
        button[data-baseweb="tab"][aria-selected="true"] p {
            color: #0F172A !important;
        }
        div[data-baseweb="tab-highlight"] {
            background-color: #0D9488 !important;
        }

        /* Placeholder Result Cards */
        .placeholder-card {
            background-color: #F8FAFC;
            border: 1px dashed #CBD5E1;
            border-radius: 10px;
            padding: 1.4rem 1.5rem;
        }
        .card-label {
            font-size: 0.78rem;
            font-weight: 500;
            color: #64748B;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }
        .card-pending {
            font-size: 1.45rem;
            font-weight: 400;
            color: #334155;
            margin: 0.4rem 0;
        }
        .card-note {
            font-size: 0.82rem;
            color: #64748B;
            line-height: 1.45;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# 3. HOME OVERVIEW SECTION
# ==============================================================================
st.markdown('<div class="eyebrow">Computational Oncology · Researcher Interface</div>', unsafe_allow_html=True)
st.markdown('<h1 class="main-title">Drug Synergy Prediction (DRS)</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">'
    'Predict combinatorial anticancer drug synergy using signature-based gene expression features '
    'derived from <strong>GDSC</strong> (drug sensitivity), <strong>DrugComb</strong> (combination synergy), '
    'and <strong>LINCS</strong> (perturbation transcriptomics).'
    '</p>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="status-banner">'
    '<strong>Development Status:</strong> Frontend interface complete. Backend ML inference, SHAP explainability, '
    'and biological pathway modules (<code>src/prediction</code> & <code>src/evaluation</code>) are currently '
    'in development. Sections below display structural UI placeholders rather than live predictions.'
    '</div>',
    unsafe_allow_html=True,
)

# ==============================================================================
# 4. TEMPORARY INTERFACE OPTION LISTS (UI Development Only)
# ==============================================================================
SAMPLE_DRUGS = [
    "Olaparib",
    "Vorinostat",
    "Trametinib",
    "Venetoclax",
    "Alpelisib",
    "Palbociclib",
    "Erlotinib",
    "Bortezomib",
]

SAMPLE_CELL_LINES = [
    "A549 (Lung Adenocarcinoma)",
    "MCF7 (Breast Adenocarcinoma)",
    "HT29 (Colorectal Adenocarcinoma)",
    "PC3 (Prostate Adenocarcinoma)",
    "A375 (Melanoma)",
    "K562 (Chronic Myelogenous Leukemia)",
]

# ==============================================================================
# 5. PREDICTION INPUT BAR (Searchable Dropdowns + Validation)
# ==============================================================================
st.subheader("Select Combination & Cell Line")

col1, col2, col3, col4 = st.columns([1.3, 1.3, 1.9, 0.9], gap="medium", vertical_alignment="bottom")

with col1:
    drug_1 = st.selectbox(
        "Drug 1",
        options=SAMPLE_DRUGS,
        index=None,
        placeholder="Search or select Drug 1...",
    )

with col2:
    drug_2 = st.selectbox(
        "Drug 2",
        options=SAMPLE_DRUGS,
        index=None,
        placeholder="Search or select Drug 2...",
    )

with col3:
    cell_line = st.selectbox(
        "Cancer Cell Line",
        options=SAMPLE_CELL_LINES,
        index=None,
        placeholder="Search or select cell line...",
    )

with col4:
    predict_clicked = st.button("Predict", width="stretch")

if predict_clicked:
    if not drug_1 or not drug_2 or not cell_line:
        st.warning("Incomplete selection: Please choose Drug 1, Drug 2, and a Cancer Cell Line before running a prediction.")
        st.session_state["active_query"] = None
    elif drug_1 == drug_2:
        st.error("Invalid combination: Drug 1 and Drug 2 must be two distinct compounds.")
        st.session_state["active_query"] = None
    else:
        st.session_state["active_query"] = {
            "drug_1": drug_1,
            "drug_2": drug_2,
            "cell_line": cell_line,
        }

st.markdown("<div style='height: 1.25rem;'></div>", unsafe_allow_html=True)

# ==============================================================================
# 6. OUTPUT WORKSPACE (Results, SHAP Explainability & Biological Pathways)
# ==============================================================================
active = st.session_state.get("active_query")

if not active:
    st.info("Select Drug 1, Drug 2, and a Cancer Cell Line above, then click **Predict** to inspect the output layout.")
else:
    st.caption(
        f"Active Query: **{active['drug_1']}** + **{active['drug_2']}** in **{active['cell_line']}** "
        f"*(UI Layout Preview — Awaiting Backend API)*"
    )

    tab_results, tab_shap, tab_pathways = st.tabs([
        "Prediction Results",
        "SHAP Explainability",
        "Biological Pathways",
    ])

    # --- TAB 1: PREDICTION RESULTS ---
    with tab_results:
        r_col1, r_col2 = st.columns(2, gap="large")

        with r_col1:
            st.markdown(
                """
                <div class="placeholder-card">
                    <div class="card-label">Predicted Synergy Score (ZIP / Loewe)</div>
                    <div class="card-pending">Awaiting Model Output</div>
                    <div class="card-note">
                        Will display the predicted synergy score once <code>src/prediction</code> is connected.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with r_col2:
            st.markdown(
                """
                <div class="placeholder-card">
                    <div class="card-label">Synergy Classification</div>
                    <div class="card-pending">Threshold Not Yet Validated</div>
                    <div class="card-note">
                        Will classify the pair as Synergistic or Non-Synergistic once a validated threshold is available.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)
        st.markdown(
            "**Prediction Summary:** Once connected to the trained model, this panel will summarize whether "
            "the drug pair exhibits predicted synergy in the selected cell line and flag any out-of-distribution warnings."
        )

    # --- TAB 2: SHAP EXPLAINABILITY ---
    with tab_shap:
        st.markdown("##### Important Gene-Expression Features (SHAP Attribution)")
        st.caption(
            "UI Layout Preview: Once the SHAP pipeline in src/evaluation is ready, this section will display "
            "the top LINCS signature genes and their positive or negative contributions."
        )

        placeholder_genes = pd.DataFrame({
            "Gene Symbol": ["[Pending Backend]", "[Pending Backend]", "[Pending Backend]"],
            "Gene Information": [
                "Awaiting LINCS signature annotation",
                "Awaiting LINCS signature annotation",
                "Awaiting LINCS signature annotation",
            ],
            "Contribution Direction": ["Positive (+ Synergy) / Negative (-)", "Pending", "Pending"],
            "SHAP Value": ["—", "—", "—"],
        })
        st.dataframe(placeholder_genes, width="stretch", hide_index=True)

    # --- TAB 3: BIOLOGICAL PATHWAY INTERPRETATION ---
    with tab_pathways:
        st.markdown("##### Enriched Biological Pathways")
        st.caption(
            "UI Layout Preview: Once pathway enrichment is implemented in src/evaluation, enriched pathways, "
            "enrichment scores, and adjusted p-values will populate below."
        )

        placeholder_pathways = pd.DataFrame({
            "Enriched Pathway": ["[Pending Pathway Pipeline]", "[Pending Pathway Pipeline]"],
            "Enrichment Score": ["—", "—"],
            "Adjusted p-value": ["—", "—"],
            "Key Overlapping Genes": ["Awaiting enrichment output", "Awaiting enrichment output"],
        })
        st.dataframe(placeholder_pathways, width="stretch", hide_index=True)

        st.markdown(
            "**Scientific Limitations:** Pathway enrichment reflects transcriptional signatures from in vitro "
            "cell-line perturbation assays (LINCS/GDSC) and requires experimental validation prior to translational conclusions."
        )

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    # Exportable Query Summary (Clearly labeled as layout preview)
    export_payload = json.dumps(
        {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "status": "UI_LAYOUT_PREVIEW_BACKEND_PENDING",
            "inputs": active,
            "prediction": None,
            "shap_features": None,
            "enriched_pathways": None,
        },
        indent=2,
    )
    st.download_button(
        label="Export Query Template (JSON)",
        data=export_payload,
        file_name=f"drs_query_{active['drug_1']}_{active['drug_2']}.json".lower(),
        mime="application/json",
    )

# ==============================================================================
# 7. MODEL & DATASET REFERENCE INFORMATION
# ==============================================================================
st.markdown("<div style='height: 1.5rem;'></div>", unsafe_allow_html=True)
with st.expander("Model & Dataset Information"):
    st.markdown(
        """
- **Primary Methodology:** Signature-based gene expression modeling for anticancer drug combination synergy prediction (2025 oncology reference framework).
- **Training & Feature Datasets:**
  - **GDSC:** Individual anticancer drug sensitivity and response profiles.
  - **DrugComb:** Observed combinatorial drug synergy measurements.
  - **LINCS:** Drug perturbation-induced gene-expression signatures.
- **Planned Pipeline Integrations:** `src/prediction` (model inference) and `src/evaluation` (SHAP feature attribution & pathway enrichment).
        """
    )