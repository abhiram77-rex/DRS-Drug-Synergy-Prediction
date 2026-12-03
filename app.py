import html
import json
from datetime import datetime, timezone
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.prediction.predictor import get_available_drugs, predict_synergy
from src.evaluation.explainability import explain_synergy, get_top_features

# ==============================================================================
# 1. PAGE CONFIGURATION
# ==============================================================================
st.set_page_config(
    page_title="DRS | Explainable Drug Synergy Platform",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ==============================================================================
# 2. MINIMALIST CLINICAL STYLING (Pure White, High-Contrast Interactive Palette)
# ==============================================================================
st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

        /* Global Canvas: Dark Tech Background with Subtle Grid */
        html, body, [class*="css"], .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
            background-color: #0B1120 !important;
            background-image: 
                linear-gradient(rgba(6, 182, 212, 0.05) 1px, transparent 1px),
                linear-gradient(90deg, rgba(6, 182, 212, 0.05) 1px, transparent 1px) !important;
            background-size: 35px 35px !important;
            color: #E2E8F0 !important;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
        }
        #MainMenu, footer, header {visibility: hidden;}
        .block-container {
            padding-top: 2.25rem !important;
            padding-bottom: 3.5rem !important;
            padding-left: 3.5rem !important;
            padding-right: 3.5rem !important;
            max-width: 1340px !important;
        }

        /* Typography & Headers */
        h1, h2, h3, h4, h5, h6, p, span, div, label { color: #E2E8F0 !important; }
        
        .eyebrow {
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.15em;
            text-transform: uppercase;
            color: #2DD4BF !important;
            text-shadow: 0 0 10px rgba(45, 212, 191, 0.4);
            margin-bottom: 0.3rem;
        }
        .main-title {
            font-size: 2.15rem;
            font-weight: 600;
            color: #06B6D4 !important;
            text-shadow: 0 0 15px rgba(6, 182, 212, 0.3);
            margin: 0 0 0.5rem 0;
            letter-spacing: -0.02em;
        }
        .subtitle {
            font-size: 1rem;
            font-weight: 400;
            color: #94A3B8 !important;
            line-height: 1.6;
            margin-bottom: 1.5rem;
            max-width: 880px;
        }

        /* Inline Code Pills */
        code {
            background-color: rgba(15, 23, 42, 0.8) !important;
            color: #2DD4BF !important;
            border: 1px solid rgba(45, 212, 191, 0.3);
            border-radius: 6px;
            padding: 2px 6px;
            font-size: 0.85rem;
        }

        /* Dropdowns & Text Inputs */
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div {
            background-color: rgba(15, 23, 42, 0.7) !important;
            border: 1px solid rgba(6, 182, 212, 0.3) !important;
            border-radius: 8px !important;
            min-height: 46px;
            transition: all 0.2s ease;
        }
        div[data-baseweb="select"] > div:hover,
        div[data-baseweb="input"] > div:hover {
            border-color: #06B6D4 !important;
            box-shadow: 0 0 10px rgba(6, 182, 212, 0.3) !important;
        }
        div[data-baseweb="select"] span, div[data-baseweb="input"] input {
            color: #F8FAFC !important;
            font-weight: 500 !important;
        }
        div[data-baseweb="select"] svg { fill: #94A3B8 !important; }
        
        /* Dropdown Popover Menus */
        div[data-baseweb="popover"], ul[data-baseweb="menu"] {
            background-color: #0F172A !important;
            border: 1px solid #06B6D4 !important;
            border-radius: 8px !important;
        }
        ul[data-baseweb="menu"] li { color: #E2E8F0 !important; background-color: transparent !important; }
        ul[data-baseweb="menu"] li:hover, ul[data-baseweb="menu"] li[aria-selected="true"] {
            background-color: rgba(6, 182, 212, 0.2) !important;
            color: #2DD4BF !important;
        }

        /* Primary Button (Predict Synergy) */
        button[kind="primary"] {
            background: linear-gradient(135deg, #06B6D4 0%, #3B82F6 100%) !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 8px !important;
            font-weight: 600 !important;
            min-height: 46px;
            box-shadow: 0 0 15px rgba(6, 182, 212, 0.4) !important;
            transition: all 0.2s ease;
        }
        button[kind="primary"] p { color: #FFFFFF !important; }
        button[kind="primary"]:hover {
            box-shadow: 0 0 25px rgba(6, 182, 212, 0.6) !important;
            transform: translateY(-1px);
        }

        /* Secondary Buttons (Presets) */
        button[kind="secondary"] {
            background-color: rgba(15, 23, 42, 0.6) !important;
            color: #E2E8F0 !important;
            border: 1px solid rgba(6, 182, 212, 0.3) !important;
            border-radius: 8px !important;
            font-weight: 500 !important;
            transition: all 0.2s ease;
        }
        button[kind="secondary"] p { color: #E2E8F0 !important; }
        button[kind="secondary"]:hover {
            border-color: #2DD4BF !important;
            box-shadow: 0 0 12px rgba(45, 212, 191, 0.3) !important;
        }

        /* Glassmorphism Cards */
        .metric-card, .pathway-card, .clinical-banner, .drs-table-wrap {
            background: rgba(30, 41, 59, 0.5) !important;
            border: 1px solid rgba(6, 182, 212, 0.2) !important;
            border-radius: 12px;
            padding: 1.5rem;
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.3);
            transition: transform 0.2s ease, border-color 0.2s ease;
        }
        .metric-card:hover, .pathway-card:hover {
            border-color: rgba(45, 212, 191, 0.5) !important;
            transform: translateY(-2px);
        }
        .clinical-banner { border-left: 4px solid #06B6D4 !important; }
        .pathway-card { border-left: 4px solid #2DD4BF !important; }

        /* Text inside Cards */
        .card-label {
            font-size: 0.8rem;
            font-weight: 600;
            color: #94A3B8;
            text-transform: uppercase;
            letter-spacing: 0.1em;
            margin-bottom: 0.5rem;
        }
        .card-score {
            font-size: 2.4rem;
            font-weight: 600;
            color: #2DD4BF;
            text-shadow: 0 0 15px rgba(45, 212, 191, 0.3);
            margin: 0.2rem 0 0.5rem 0;
        }
        .card-note { font-size: 0.9rem; color: #CBD5E1; }

        /* Dark Mode Tables */
        .drs-table-wrap { overflow: hidden; margin-top: 1rem; padding: 0 !important; }
        table.drs-table { width: 100%; border-collapse: collapse; background: transparent; }
        table.drs-table thead th {
            background-color: rgba(15, 23, 42, 0.9);
            color: #2DD4BF;
            font-weight: 600;
            font-size: 0.8rem;
            text-transform: uppercase;
            padding: 1rem;
            border-bottom: 1px solid #06B6D4;
        }
        table.drs-table tbody td {
            padding: 0.85rem 1rem;
            border-bottom: 1px solid rgba(6, 182, 212, 0.1);
            color: #E2E8F0;
        }
        table.drs-table tbody tr:hover { background-color: rgba(6, 182, 212, 0.08); }

        /* Badges & Chips */
        .badge-pos {
            background-color: rgba(45, 212, 191, 0.15);
            color: #2DD4BF;
            border: 1px solid rgba(45, 212, 191, 0.3);
            font-weight: 600;
            font-size: 0.8rem;
            padding: 4px 10px;
            border-radius: 6px;
        }
        .badge-neg {
            background-color: rgba(148, 163, 184, 0.15);
            color: #94A3B8;
            border: 1px solid rgba(148, 163, 184, 0.3);
            font-weight: 600;
            font-size: 0.8rem;
            padding: 4px 10px;
            border-radius: 6px;
        }
        .gene-chip {
            background-color: rgba(15, 23, 42, 0.6);
            border: 1px solid rgba(6, 182, 212, 0.3);
            color: #E2E8F0;
            font-size: 0.8rem;
            font-weight: 500;
            padding: 3px 10px;
            border-radius: 6px;
            margin: 0.25rem 0.35rem 0 0;
            display: inline-block;
        }

        /* ZIP Score Spectrum Bar */
        .spectrum-track {
            background: linear-gradient(90deg, #475569 0%, #1E293B 50%, #2DD4BF 100%) !important;
            border: 1px solid rgba(6, 182, 212, 0.3) !important;
        }
        .spectrum-pin {
            background-color: #0F172A !important;
            border: 2.5px solid #2DD4BF !important;
            box-shadow: 0 0 10px rgba(45, 212, 191, 0.8) !important;
        }
        .spectrum-labels { color: #94A3B8 !important; }
        
        /* Tabs */
        button[data-baseweb="tab"] p { color: #94A3B8 !important; }
        button[data-baseweb="tab"][aria-selected="true"] p { color: #2DD4BF !important; text-shadow: 0 0 8px rgba(45, 212, 191, 0.4); }
        button[data-baseweb="tab"][aria-selected="true"] { border-bottom: 2px solid #2DD4BF !important; }
        div[data-baseweb="tab-highlight"] { background-color: #2DD4BF !important; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==============================================================================
# 3. HELPER UTILITIES (Backend Execution, Normalization & Visualization)
# ==============================================================================
@st.cache_data(show_spinner=False)
def load_drug_catalog() -> list[str]:
    """Fetch available compounds from the live prediction backend."""
    drugs = get_available_drugs()
    return sorted(list(drugs)) if drugs else []


def extract_zip_score(raw_prediction: Any) -> float:
    """Extract numeric Symmetry-Averaged ZIP score whether backend returns float or dict."""
    if isinstance(raw_prediction, dict):
        for key in ("zip_score", "symmetry_averaged_zip", "score", "prediction"):
            if key in raw_prediction and raw_prediction[key] is not None:
                return float(raw_prediction[key])
        raise ValueError(f"Could not locate ZIP score key in prediction payload: {list(raw_prediction.keys())}")
    return float(raw_prediction)


def normalize_features_df(df: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """Standardize gene_symbol, gene_id, drug_name, biological_pathway, and SHAP impact columns."""
    clean_df = df.copy()

    shap_col = "shap_value" if "shap_value" in clean_df.columns else next(
        (
            c for c in clean_df.columns
            if c not in ("rank", "gene_id", "feature_value", "gene_symbol", "biological_pathway")
            and pd.api.types.is_numeric_dtype(clean_df[c])
        ),
        None,
    )
    if shap_col is None:
        clean_df["shap_value"] = 0.0
        shap_col = "shap_value"

    if "gene_symbol" not in clean_df.columns:
        clean_df["gene_symbol"] = clean_df.get("feature", "Unknown Gene")
    if "biological_pathway" not in clean_df.columns:
        clean_df["biological_pathway"] = "Unmapped Pathway"
    if "drug_name" not in clean_df.columns:
        clean_df["drug_name"] = clean_df.get("drug", "Combination")
    if "gene_id" not in clean_df.columns:
        clean_df["gene_id"] = ""

    clean_df["biological_pathway"] = clean_df["biological_pathway"].replace(
        {"Unmapped Pathway": "LINCS Signature (Pathway Unassigned)"}
    )

    def format_gene_label(row: pd.Series) -> str:
        symbol = str(row["gene_symbol"]).strip()
        gid = str(row["gene_id"]).strip()
        if symbol in ("", "Unknown Gene", "nan") and gid and gid != "nan":
            return f"Entrez Gene {gid}"
        if gid and gid != "nan":
            return f"{symbol} (Entrez: {gid})"
        return symbol

    clean_df["Gene Label"] = clean_df.apply(format_gene_label, axis=1)
    clean_df["Direction"] = clean_df[shap_col].apply(
        lambda v: "Positive (+ Synergy)" if v >= 0 else "Negative (- Antagonism)"
    )
    return clean_df, shap_col


def run_combination_analysis(drug_1: str, drug_2: str) -> None:
    """Execute live XGBoost inference + SHAP extraction and append to session comparison log."""
    raw_pred = predict_synergy(drug_1, drug_2)
    zip_score = extract_zip_score(raw_pred)
    raw_features_df = get_top_features(drug_1, drug_2)
    norm_df, shap_col = normalize_features_df(raw_features_df)

    st.session_state["drs_analysis"] = {
        "drug_1": drug_1,
        "drug_2": drug_2,
        "zip_score": zip_score,
        "raw_prediction": raw_pred,
        "features_df": raw_features_df,
    }

    # Log to session comparison history
    history: list[dict[str, Any]] = st.session_state.setdefault("drs_history", [])
    top_driver = (
        f"{norm_df.iloc[0]['drug_name']} · {norm_df.iloc[0]['Gene Label']}"
        if not norm_df.empty
        else "N/A"
    )
    top_shap = float(norm_df.iloc[0][shap_col]) if not norm_df.empty else 0.0

    entry = {
        "drug_1": drug_1,
        "drug_2": drug_2,
        "zip_score": zip_score,
        "top_driver": top_driver,
        "top_shap": top_shap,
        "timestamp": datetime.now(timezone.utc).strftime("%H:%M:%S UTC"),
    }
    # Replace if exact pair already exists, otherwise prepend
    history[:] = [h for h in history if not (h["drug_1"] == drug_1 and h["drug_2"] == drug_2)]
    history.insert(0, entry)


def render_gene_pathway_impact_chart(df: pd.DataFrame, shap_col: str, top_n: int) -> plt.Figure:
    """Render a full-width horizontal SHAP impact bar chart customized for dark mode."""
    plot_df = df.head(top_n).iloc[::-1].copy()
    labels = [
        f"{row['drug_name']} · {row['Gene Label']}  |  {row['biological_pathway']}"
        for _, row in plot_df.iterrows()
    ]
    values = plot_df[shap_col].astype(float).tolist()
    
    # Cyan for positive synergy, Muted slate for negative
    colors = ["#2DD4BF" if v >= 0 else "#64748B" for v in values]

    fig, ax = plt.subplots(figsize=(11.5, max(3.6, len(plot_df) * 0.43)), dpi=150)
    
    # Set dark canvas backgrounds
    fig.patch.set_facecolor("#0B1120")
    ax.set_facecolor("#0B1120")

    y_pos = range(len(labels))
    bars = ax.barh(y_pos, values, height=0.56, color=colors, edgecolor="none")

    max_abs = max((abs(v) for v in values), default=1.0) or 1.0
    offset = max_abs * 0.025

    for bar, val in zip(bars, values):
        x_pos = val + offset if val >= 0 else val - offset
        ha = "left" if val >= 0 else "right"
        ax.text(
            x_pos,
            bar.get_y() + bar.get_height() / 2,
            f"{val:+.4f}",
            va="center",
            ha=ha,
            fontsize=8.5,
            color="#E2E8F0",  # Light text for the bar values
            fontweight="600",
        )

    ax.axvline(0, color="#475569", linewidth=1.2)
    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(labels, fontsize=8.8, color="#CBD5E1")
    ax.set_xlim(-max_abs * 1.25, max_abs * 1.25)
    ax.set_xlabel("SHAP Impact on Symmetry-Averaged ZIP Score", fontsize=9, color="#94A3B8", labelpad=8)
    
    ax.set_title(
        f"Top {len(plot_df)} Gene-Level SHAP Contributions & Mapped Biological Pathways",
        fontsize=10.5,
        fontweight="600",
        color="#2DD4BF",  # Cyan title
        loc="left",
        pad=12,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#334155")
    ax.spines["bottom"].set_color("#334155")
    ax.tick_params(axis="x", colors="#94A3B8", labelsize=8.5)
    ax.tick_params(axis="y", length=0)
    
    # Cyan-tinted dashed grid lines
    ax.grid(axis="x", linestyle="--", alpha=0.15, color="#06B6D4")
    ax.set_axisbelow(True)

    plt.tight_layout()
    return fig


def render_clean_html_table(headers: list[str], rows_html: list[str]) -> str:
    """Render a full-width, pure-white HTML table immune to Streamlit canvas dark-mode overrides."""
    th_html = "".join(f"<th>{html.escape(h)}</th>" for h in headers)
    tbody_html = "".join(rows_html)
    return f"""
    <div class="drs-table-wrap">
        <table class="drs-table">
            <thead><tr>{th_html}</tr></thead>
            <tbody>{tbody_html}</tbody>
        </table>
    </div>
    """


# ==============================================================================
# 4. HOME OVERVIEW SECTION
# ==============================================================================
st.markdown('<div class="eyebrow">Computational Oncology · Explainable AI Platform</div>', unsafe_allow_html=True)
st.markdown('<h1 class="main-title">Drug Synergy Prediction (DRS)</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="subtitle">'
    'Predict combinatorial anticancer drug synergy and interrogate underlying transcriptional mechanisms using '
    'signature-based gene expression features from <strong>GDSC</strong>, <strong>DrugComb</strong>, and '
    '<strong>LINCS</strong> with gene-to-pathway SHAP attribution.'
    '</p>',
    unsafe_allow_html=True,
)

# ==============================================================================
# 5. INTERACTIVE COMBINATION INPUT BAR & BENCHMARK PRESETS
# ==============================================================================
 # --- NEW FILE UPLOAD CODE ---
st.markdown("### 🔬 Test Custom Drug Signatures")
st.info("Upload a CSV containing a custom drug name and its 12,328 LINCS L1000 gene expression values.")

st.session_state.setdefault("last_uploaded_key", None)
st.session_state.setdefault("custom_uploaded_names", set())

uploaded_file = st.file_uploader("Upload Custom Drug CSV", type=["csv"])

if uploaded_file is not None:
    file_key = f"{uploaded_file.name}:{uploaded_file.size}"
    
    # Only process if we haven't parsed this exact file yet
    if file_key != st.session_state["last_uploaded_key"]:
        try:
            user_df = pd.read_csv(uploaded_file)
            existing_df = pd.read_csv("data/processed/drs_features.csv")
            
            if "DRUG_NAME_LOWER" in user_df.columns:
                user_df["DRUG_NAME_LOWER"] = user_df["DRUG_NAME_LOWER"].astype(str).str.strip().str.lower()
                
                # Check for duplicates
                known_names = set(existing_df["DRUG_NAME_LOWER"].astype(str).str.strip().str.lower())
                new_drugs = user_df[~user_df["DRUG_NAME_LOWER"].isin(known_names)].copy()
                
                if not new_drugs.empty:
                    try:
                        new_drugs = new_drugs[existing_df.columns]
                        
                        # 1. Write to disk so the prediction backend can run inference
                        new_drugs.to_csv("data/processed/drs_features.csv", mode="a", header=False, index=False)
                        
                        # 2. Save names to memory to instantly bypass any backend cache
                        st.session_state["custom_uploaded_names"].update(new_drugs["DRUG_NAME_LOWER"].tolist())
                        
                        load_drug_catalog.clear()
                        # --- CLEAR BACKEND MEMORY CACHE ---
                        from src.prediction.predictor import load_features, feature_layout
                        load_features.cache_clear()
                        feature_layout.cache_clear()
                        # ----------------------------------
                        st.session_state["last_uploaded_key"] = file_key
                        st.session_state["upload_success_msg"] = f"Successfully injected {len(new_drugs)} custom drug(s)!"
                        st.rerun()
                        
                    except KeyError:
                        st.error("Upload failed: The uploaded CSV is missing required gene columns.")
                else:
                    st.session_state["last_uploaded_key"] = file_key
                    st.info("No new drugs found. They are already in the catalog.")
            else:
                st.error("Uploaded CSV must contain a 'DRUG_NAME_LOWER' column.")
                
        except Exception as e:
            st.error(f"Error processing custom dataset: {e}")

if "upload_success_msg" in st.session_state:
    st.success(st.session_state.pop("upload_success_msg"))
# --- END NEW FILE UPLOAD CODE ---

try:
    available_drugs = load_drug_catalog()
except Exception as exc:
    st.error(f"Failed to load drug catalog from `src.prediction.predictor.get_available_drugs()`: {exc}")
    st.stop()
dropdown_options = sorted(set(available_drugs).union(st.session_state.get("custom_uploaded_names", set())))
st.session_state.setdefault("selected_drug_1", None)
st.session_state.setdefault("selected_drug_2", None)

st.subheader("Select Drug Combination")

# Quick-Load Benchmark Combinations (One-Click Exploration)
presets = [
    ("entinostat", "crizotinib", "Synergistic Benchmark: entinostat + crizotinib"),
    ("dasatinib", "erlotinib", "Kinase Pair: dasatinib + erlotinib"),
    ("vorinostat", "lapatinib", "HDAC + EGFR Pair: vorinostat + lapatinib"),
]
valid_presets = [(a, b, lbl) for a, b, lbl in presets if a in available_drugs and b in available_drugs]

if valid_presets:
    p_cols = st.columns([0.85] + [1.2] * len(valid_presets), gap="small", vertical_alignment="center")
    with p_cols[0]:
        st.caption("Quick-Load Pairs:")
    for idx, (pa, pb, plabel) in enumerate(valid_presets, start=1):
        with p_cols[idx]:
            if st.button(plabel, key=f"preset_{pa}_{pb}", type="secondary", width="stretch"):
                st.session_state["selected_drug_1"] = pa
                st.session_state["selected_drug_2"] = pb
                with st.spinner(f"Running XGBoost inference and SHAP mapping for {pa} + {pb}..."):
                    try:
                        run_combination_analysis(pa, pb)
                    except Exception as exc:
                        st.error(f"Backend execution error: {exc}")

col1, col_swap, col2, col3 = st.columns([1.55, 0.32, 1.55, 0.95], gap="small", vertical_alignment="bottom")

with col1:
    drug_1 = st.selectbox(
        "Drug 1",
        options=dropdown_options,
        key="selected_drug_1",
        placeholder="Search or select Drug 1...",
    )

with col_swap:
    if st.button("⇄", key="swap_drugs_btn", type="secondary", help="Swap Drug 1 & Drug 2 to verify symmetry invariance", width="stretch"):
        d1_curr = st.session_state.get("selected_drug_1")
        d2_curr = st.session_state.get("selected_drug_2")
        st.session_state["selected_drug_1"] = d2_curr
        st.session_state["selected_drug_2"] = d1_curr
        if d1_curr and d2_curr and d1_curr != d2_curr:
            with st.spinner(f"Verifying order invariance for {d2_curr} + {d1_curr}..."):
                try:
                    run_combination_analysis(d2_curr, d1_curr)
                except Exception as exc:
                    st.error(f"Backend execution error: {exc}")
        st.rerun()

with col2:
    drug_2 = st.selectbox(
        "Drug 2",
        options=dropdown_options,
        key="selected_drug_2",
        placeholder="Search or select Drug 2...",
    )

with col3:
    predict_clicked = st.button("Predict Synergy", type="primary", width="stretch")

if predict_clicked:
    if not drug_1 or not drug_2:
        st.warning("Incomplete selection: Please select both Drug 1 and Drug 2 before running synergy analysis.")
        st.session_state.pop("drs_analysis", None)
    elif drug_1 == drug_2:
        st.error("Invalid combination: Drug 1 and Drug 2 must be two distinct compounds.")
        st.session_state.pop("drs_analysis", None)
    else:
        with st.spinner(f"Running XGBoost inference and SHAP biological mapping for {drug_1} + {drug_2}..."):
            try:
                run_combination_analysis(drug_1, drug_2)
            except Exception as exc:
                st.error(f"Backend execution error for {drug_1} + {drug_2}: {exc}")
                st.session_state.pop("drs_analysis", None)

st.markdown("<div style='height: 1.15rem;'></div>", unsafe_allow_html=True)

# ==============================================================================
# 6. EXPLAINABLE AI & BIOLOGICAL INTERPRETATION WORKSPACE
# ==============================================================================
analysis = st.session_state.get("drs_analysis")

if not analysis:
    st.markdown(
        """
        <div class="clinical-banner">
            Select <strong>Drug 1</strong> and <strong>Drug 2</strong> above—or click one of the <strong>Quick-Load Pairs</strong>—then
            click <strong>Predict Synergy</strong> to explore Symmetry-Averaged ZIP scores, interactive SHAP feature filters,
            and biological pathway attributions.
        </div>
        """,
        unsafe_allow_html=True,
    )
else:
    d1 = analysis["drug_1"]
    d2 = analysis["drug_2"]
    zip_score = analysis["zip_score"]
    features_df, shap_col = normalize_features_df(analysis["features_df"])

    st.caption(f"Active Combination: **{d1}** + **{d2}** · Universal Drug–Drug Interaction Model")

    # Top Summary Row: Symmetry-Averaged ZIP Score + Spectrum Gauge + Primary Driver
    top_row = features_df.iloc[0] if not features_df.empty else None
    m_col1, m_col2 = st.columns([1.05, 1.55], gap="large")

    # Clamp ZIP score between -4 and +4 for visual pin placement
    clamped_pct = max(4.0, min(96.0, ((zip_score + 4.0) / 8.0) * 100.0))
    regime_label = (
        "Synergistic Regime (+)" if zip_score > 0.5
        else "Antagonistic Regime (−)" if zip_score < -0.5
        else "Near-Additive Regime (~0)"
    )

    with m_col1:
        st.markdown(
            f"""
            <div class="metric-card">
                <div class="card-label">Symmetry-Averaged ZIP Score · {regime_label}</div>
                <div class="card-score">{zip_score:+.3f}</div>
                <div class="spectrum-wrap">
                    <div class="spectrum-track">
                        <div class="spectrum-pin" style="left: {clamped_pct:.1f}%;"></div>
                    </div>
                    <div class="spectrum-labels">
                        <span>Antagonistic (−)</span>
                        <span>Additive (0)</span>
                        <span>Synergistic (+)</span>
                    </div>
                </div>
                <div class="card-note">
                    Order-invariant score averaged across (<code>{html.escape(d1)}</code>, <code>{html.escape(d2)}</code>) and (<code>{html.escape(d2)}</code>, <code>{html.escape(d1)}</code>).
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with m_col2:
        if top_row is not None:
            top_gene = html.escape(str(top_row["Gene Label"]))
            top_pathway = html.escape(str(top_row["biological_pathway"]))
            top_drug = html.escape(str(top_row["drug_name"]))
            top_val = float(top_row[shap_col])
            pos_count = int((features_df[shap_col] >= 0).sum())
            neg_count = int((features_df[shap_col] < 0).sum())
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="card-label">Primary Transcriptional Driver</div>
                    <div class="card-score" style="font-size: 1.4rem; margin-top: 0.45rem;">
                        {top_gene} <span style="color:#64748B; font-weight:300;">→</span> {top_pathway}
                    </div>
                    <div class="card-note" style="margin-bottom: 0.65rem;">
                        Perturbed by <code>{top_drug}</code> · Highest-magnitude attribution (SHAP impact: <code>{top_val:+.4f}</code>).
                    </div>
                    <div class="card-note">
                        Top Features Balance: <span class="badge-pos">{pos_count} Pro-Synergy (+)</span> &nbsp;
                        <span class="badge-neg">{neg_count} Anti-Synergy (−)</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height: 1.25rem;'></div>", unsafe_allow_html=True)

    # Core Interactive Tabs (Including Session Comparison History)
    history_count = len(st.session_state.get("drs_history", []))
    tab_shap, tab_pathways, tab_compare = st.tabs([
        "SHAP Explainability",
        "Biological Pathways",
        f"Session Comparison ({history_count})",
    ])

    # --- TAB 1: INTERACTIVE SHAP EXPLAINABILITY ---
    with tab_shap:
        st.markdown("##### Interactive Gene-Level SHAP Feature Explorer")
        st.caption(
            "Filter attributions by drug compound, effect direction, or gene identifier to isolate the drivers of synergy."
        )

        # Interactive Filter Bar
        f_col1, f_col2, f_col3 = st.columns([1.25, 1.15, 1.1], gap="medium")
        with f_col1:
            drug_filter = st.radio(
                "Filter by Compound",
                options=["Both Compounds", d1, d2],
                horizontal=True,
                key="shap_drug_filter",
            )
        with f_col2:
            direction_filter = st.radio(
                "Effect Direction",
                options=["All Effects", "Positive (+)", "Negative (−)"],
                horizontal=True,
                key="shap_dir_filter",
            )
        with f_col3:
            search_gene = st.text_input(
                "Search Gene ID / Symbol / Pathway",
                placeholder="e.g. 1981, 821, LINCS...",
                key="shap_gene_search",
            )

        filtered_df = features_df.copy()
        if drug_filter != "Both Compounds":
            filtered_df = filtered_df[filtered_df["drug_name"].astype(str).str.lower() == drug_filter.lower()]
        if direction_filter == "Positive (+)":
            filtered_df = filtered_df[filtered_df[shap_col] >= 0]
        elif direction_filter == "Negative (−)":
            filtered_df = filtered_df[filtered_df[shap_col] < 0]
        if search_gene.strip():
            q = search_gene.strip().lower()
            mask = (
                filtered_df["Gene Label"].astype(str).str.lower().str.contains(q, regex=False)
                | filtered_df["biological_pathway"].astype(str).str.lower().str.contains(q, regex=False)
                | filtered_df["drug_name"].astype(str).str.lower().str.contains(q, regex=False)
            )
            filtered_df = filtered_df[mask]

        if filtered_df.empty:
            st.warning("No gene attributions match your active filter criteria. Reset a filter above to view features.")
        else:
            max_bars = min(15, len(filtered_df))
            if max_bars > 3:
                top_n = st.slider(
                    "Number of Top Genes Displayed in Chart",
                    min_value=3,
                    max_value=max_bars,
                    value=min(10, max_bars),
                    key="shap_top_n_slider",
                )
            else:
                top_n = max_bars

            impact_fig = render_gene_pathway_impact_chart(filtered_df, shap_col, top_n=top_n)
            st.pyplot(impact_fig, width="stretch")
            plt.close(impact_fig)

            try:
                backend_fig = explain_synergy(d1, d2)
                if isinstance(backend_fig, plt.Figure):
                    with st.expander("Model Waterfall Attribution (`explain_synergy`)"):
                        st.pyplot(backend_fig, width="stretch")
                        plt.close(backend_fig)
            except Exception:
                pass

            st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)
            st.markdown(f"##### Ranked Gene & Pathway Table ({len(filtered_df)} features)")

            table_rows = []
            for idx, (_, row) in enumerate(filtered_df.iterrows(), start=1):
                val = float(row[shap_col])
                badge_cls = "badge-pos" if val >= 0 else "badge-neg"
                direction_txt = "Positive (+ Synergy)" if val >= 0 else "Negative (- Antagonism)"
                table_rows.append(
                    "<tr>"
                    f"<td>{idx}</td>"
                    f"<td><code>{html.escape(str(row['drug_name']))}</code></td>"
                    f"<td><strong>{html.escape(str(row['Gene Label']))}</strong></td>"
                    f"<td>{html.escape(str(row['biological_pathway']))}</td>"
                    f"<td><code>{val:+.4f}</code></td>"
                    f"<td><span class=\"{badge_cls}\">{direction_txt}</span></td>"
                    "</tr>"
                )

            st.markdown(
                render_clean_html_table(
                    headers=["Rank", "Drug", "Gene Identifier", "Biological Pathway", "SHAP Impact", "Effect Direction"],
                    rows_html=table_rows,
                ),
                unsafe_allow_html=True,
            )

    # --- TAB 2: BIOLOGICAL PATHWAYS ---
    with tab_pathways:
        st.markdown("##### Pathway-Level Biological Interpretation")
        st.caption(
            "Aggregates gene-level SHAP attributions by biological pathway to highlight the cellular mechanisms "
            "mediating the interaction between both compounds."
        )

        pathway_summary = (
            features_df.groupby("biological_pathway", as_index=False)
            .agg(
                mapped_genes=("Gene Label", lambda s: list(dict.fromkeys(s))),
                gene_count=("Gene Label", "nunique"),
                net_shap_impact=(shap_col, "sum"),
                mean_abs_shap=(shap_col, lambda s: float(s.abs().mean())),
            )
            .sort_values(by="mean_abs_shap", ascending=False)
        )

        for _, row in pathway_summary.iterrows():
            pathway_name = html.escape(str(row["biological_pathway"]))
            net_val = float(row["net_shap_impact"])
            mean_abs = float(row["mean_abs_shap"])
            genes_html = "".join(
                f'<span class="gene-chip">{html.escape(str(g))}</span>' for g in row["mapped_genes"]
            )

            st.markdown(
                f"""
                <div class="pathway-card">
                    <div class="pathway-title">{pathway_name}</div>
                    <div class="card-note">
                        Net Pathway SHAP Impact: <code>{net_val:+.4f}</code> &nbsp;·&nbsp;
                        Mean |SHAP|: <code>{mean_abs:.4f}</code> &nbsp;·&nbsp;
                        Mapped Genes ({int(row['gene_count'])}):
                    </div>
                    <div style="margin-top: 0.35rem;">{genes_html}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height: 0.75rem;'></div>", unsafe_allow_html=True)
        st.markdown("##### Pathway Aggregation Summary")

        pathway_rows = []
        for _, row in pathway_summary.iterrows():
            genes_str = ", ".join(str(g) for g in row["mapped_genes"])
            net_val = float(row["net_shap_impact"])
            mean_abs = float(row["mean_abs_shap"])
            pathway_rows.append(
                "<tr>"
                f"<td><strong>{html.escape(str(row['biological_pathway']))}</strong></td>"
                f"<td>{html.escape(genes_str)}</td>"
                f"<td><code>{net_val:+.4f}</code></td>"
                f"<td><code>{mean_abs:.4f}</code></td>"
                "</tr>"
            )

        st.markdown(
            render_clean_html_table(
                headers=["Biological Pathway", "Contributing Genes", "Net SHAP Impact", "Mean |SHAP|"],
                rows_html=pathway_rows,
            ),
            unsafe_allow_html=True,
        )

    # --- TAB 3: SESSION COMPARISON LOG ---
    with tab_compare:
        st.markdown("##### Evaluated Drug Combinations (Session Log)")
        st.caption(
            "Compare Symmetry-Averaged ZIP scores and primary transcriptional drivers across all drug pairs tested in this session."
        )

        history_list = st.session_state.get("drs_history", [])
        if history_list:
            comp_rows = []
            for idx, item in enumerate(history_list, start=1):
                z_val = float(item["zip_score"])
                badge_cls = "badge-pos" if z_val >= 0 else "badge-neg"
                regime = "Synergistic (+)" if z_val > 0.5 else ("Antagonistic (−)" if z_val < -0.5 else "Additive (~0)")
                comp_rows.append(
                    "<tr>"
                    f"<td>{idx}</td>"
                    f"<td><code>{html.escape(item['drug_1'])}</code> + <code>{html.escape(item['drug_2'])}</code></td>"
                    f"<td><strong><code>{z_val:+.3f}</code></strong></td>"
                    f"<td><span class=\"{badge_cls}\">{regime}</span></td>"
                    f"<td>{html.escape(item['top_driver'])} (<code>{float(item['top_shap']):+.4f}</code>)</td>"
                    f"<td>{html.escape(item['timestamp'])}</td>"
                    "</tr>"
                )

            st.markdown(
                render_clean_html_table(
                    headers=["#", "Combination", "Symmetry ZIP", "Interaction Regime", "Primary Driver (SHAP)", "Evaluated"],
                    rows_html=comp_rows,
                ),
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height: 1.25rem;'></div>", unsafe_allow_html=True)

    # Exportable XAI Report (JSON)
    export_cols = [c for c in ["drug_name", "gene_id", "gene_symbol", "biological_pathway", shap_col] if c in features_df.columns]
    export_records = features_df[export_cols].to_dict(orient="records")
    export_payload = json.dumps(
        {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "combination": {"drug_1": d1, "drug_2": d2},
            "symmetry_averaged_zip_score": zip_score,
            "top_features_and_pathways": export_records,
        },
        indent=2,
    )
    st.download_button(
        label="Export XAI & Pathway Report (JSON)",
        data=export_payload,
        file_name=f"drs_xai_{d1}_{d2}.json".lower(),
        mime="application/json",
    )

# ==============================================================================
# 7. MODEL & DATASET REFERENCE INFORMATION
# ==============================================================================
st.markdown("<div style='height: 1.5rem;'></div>", unsafe_allow_html=True)
with st.expander("Model & Dataset Information"):
    st.markdown(
        """
- **Modeling Architecture:** Universal drug–drug interaction XGBoost model trained on signature-based gene expression representations (2025 oncology reference framework).
- **Target Metric:** Symmetry-Averaged ZIP (Zero Interaction Potency) synergy score.
- **Training & Feature Datasets:**
  - **GDSC:** Individual anticancer drug sensitivity and response profiles.
  - **DrugComb:** Observed combinatorial drug synergy measurements.
  - **LINCS:** Drug perturbation-induced gene-expression signatures mapped to curated biological pathways.
- **Connected Backend Modules:** `src.prediction.predictor` (`get_available_drugs`, `predict_synergy`) and `src.evaluation.explainability` (`explain_synergy`, `get_top_features`).
        """
    )