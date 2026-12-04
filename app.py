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

        /* Global Canvas: Light Beige Background */
        html, body, [class*="css"], .stApp, [data-testid="stAppViewContainer"], [data-testid="stHeader"] {
            background-color: #F5F3EB !important;
            color: #1C1E21 !important;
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

        /* Typography & Headers (Very Dark Charcoal) */
        h1, h2, h3, h4, h5, h6, p, span, div, label { color: #1C1E21 !important; }
        
        .eyebrow {
            font-size: 0.75rem;
            font-weight: 700;
            letter-spacing: 0.15em;
            text-transform: uppercase;
            color: #0066FF !important;
            margin-bottom: 0.3rem;
        }
        .main-title {
            font-size: 2.15rem;
            font-weight: 600;
            color: #111315 !important;
            margin: 0 0 0.5rem 0;
            letter-spacing: -0.02em;
        }
        .subtitle {
            font-size: 1rem;
            font-weight: 400;
            color: #4A5568 !important;
            line-height: 1.6;
            margin-bottom: 1.5rem;
            max-width: 880px;
        }

        /* Inline Code Pills */
        code {
            background-color: #E2E8F0 !important;
            color: #0052CC !important;
            border: 1px solid #CBD5E1;
            border-radius: 6px;
            padding: 2px 6px;
            font-size: 0.85rem;
        }

        /* Dropdowns & Text Inputs */
        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div {
            background-color: #FFFFFF !important;
            border: 1px solid #CBD5E1 !important;
            border-radius: 8px !important;
            min-height: 46px;
            transition: all 0.2s ease;
        }
        div[data-baseweb="select"] > div:hover,
        div[data-baseweb="input"] > div:hover {
            border-color: #0066FF !important;
            box-shadow: 0 0 0 3px rgba(0, 102, 255, 0.15) !important;
        }
        div[data-baseweb="select"] span, div[data-baseweb="input"] input {
            color: #1C1E21 !important;
            font-weight: 500 !important;
        }
        div[data-baseweb="select"] svg { fill: #4A5568 !important; }
        
        /* Dropdown Popover Menus */
        div[data-baseweb="popover"], ul[data-baseweb="menu"] {
            background-color: #FFFFFF !important;
            border: 1px solid #0066FF !important;
            border-radius: 8px !important;
            box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1) !important;
        }
        ul[data-baseweb="menu"] li { color: #1C1E21 !important; background-color: transparent !important; }
        ul[data-baseweb="menu"] li:hover, ul[data-baseweb="menu"] li[aria-selected="true"] {
            background-color: #E6F0FF !important;
            color: #0052CC !important;
            font-weight: 600 !important;
        }

        /* Primary Button (Predict Synergy & Enter Platform) */
        button[kind="primary"] {
            background-color: #0033CC !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 8px !important;
            font-weight: 700 !important;
            min-height: 46px;
            box-shadow: 0 4px 12px -1px rgba(0, 51, 204, 0.3) !important;
            transition: all 0.2s ease;
        }
        button[kind="primary"] p { color: #FFFFFF !important; }
        button[kind="primary"]:hover {
            background-color: #001A66 !important;
            transform: translateY(-1px);
            box-shadow: 0 6px 14px -1px rgba(0, 51, 204, 0.4) !important;
        }

        /* Secondary Buttons (Presets) */
        button[kind="secondary"] {
            background-color: #FFFFFF !important;
            color: #1C1E21 !important;
            border: 1px solid #CBD5E1 !important;
            border-radius: 8px !important;
            font-weight: 500 !important;
            box-shadow: 0 1px 2px rgba(0, 0, 0, 0.05) !important;
            transition: all 0.2s ease;
        }
        button[kind="secondary"] p { color: #1C1E21 !important; }
        button[kind="secondary"]:hover {
            border-color: #0066FF !important;
            color: #0052CC !important;
            background-color: #F8FAFC !important;
        }

        /* Crisp White Cards with Soft Shadows */
        .metric-card, .pathway-card, .clinical-banner, .drs-table-wrap {
            background-color: #FFFFFF !important;
            border: 1px solid #E2E8F0 !important;
            border-radius: 12px;
            padding: 1.5rem;
            box-shadow: 0 4px 15px rgba(0, 0, 0, 0.04);
            transition: transform 0.2s ease, border-color 0.2s ease;
        }
        .metric-card:hover, .pathway-card:hover {
            border-color: #0066FF !important;
            transform: translateY(-2px);
            box-shadow: 0 8px 20px rgba(0, 102, 255, 0.1);
        }
        .clinical-banner { border-left: 4px solid #0066FF !important; }
        .pathway-card { border-left: 4px solid #0066FF !important; }

        /* Text inside Cards */
        .card-label {
            font-size: 0.8rem;
            font-weight: 700;
            color: #718096;
            text-transform: uppercase;
            letter-spacing: 0.1em;
            margin-bottom: 0.5rem;
        }
        .card-score {
            font-size: 2.4rem;
            font-weight: 700;
            color: #0066FF;
            margin: 0.2rem 0 0.5rem 0;
            letter-spacing: -0.02em;
        }
        .card-note { font-size: 0.9rem; color: #4A5568; }

        /* Crisp Clean Tables */
        .drs-table-wrap { overflow: hidden; margin-top: 1rem; padding: 0 !important; }
        table.drs-table { width: 100%; border-collapse: collapse; background: #FFFFFF; }
        table.drs-table thead th {
            background-color: #F8FAFC;
            color: #4A5568;
            font-weight: 700;
            font-size: 0.8rem;
            text-transform: uppercase;
            padding: 1rem;
            border-bottom: 1px solid #E2E8F0;
        }
        table.drs-table tbody td {
            padding: 0.85rem 1rem;
            border-bottom: 1px solid #F1F5F9;
            color: #1C1E21;
        }
        table.drs-table tbody tr:hover { background-color: #F8FAFC; }

        /* Badges & Chips */
        .badge-pos {
            background-color: #E6F0FF;
            color: #0052CC;
            border: 1px solid #0066FF;
            font-weight: 700;
            font-size: 0.8rem;
            padding: 4px 10px;
            border-radius: 6px;
        }
        .badge-neg {
            background-color: #F1F5F9;
            color: #4A5568;
            border: 1px solid #CBD5E1;
            font-weight: 600;
            font-size: 0.8rem;
            padding: 4px 10px;
            border-radius: 6px;
        }
        .gene-chip {
            background-color: #F8FAFC;
            border: 1px solid #E2E8F0;
            color: #1C1E21;
            font-size: 0.8rem;
            font-weight: 600;
            padding: 3px 10px;
            border-radius: 6px;
            margin: 0.25rem 0.35rem 0 0;
            display: inline-block;
        }

        /* ZIP Score Spectrum Bar */
        .spectrum-track {
            background: linear-gradient(90deg, #A0AEC0 0%, #E2E8F0 50%, #0066FF 100%) !important;
            border: 1px solid #E2E8F0 !important;
        }
        .spectrum-pin {
            background-color: #1C1E21 !important;
            border: 2.5px solid #0066FF !important;
            box-shadow: 0 1px 4px rgba(0, 0, 0, 0.2) !important;
        }
        .spectrum-labels { color: #718096 !important; }
        
        /* Tabs */
        button[data-baseweb="tab"] p { color: #718096 !important; }
        button[data-baseweb="tab"][aria-selected="true"] p { color: #0052CC !important; font-weight: 700 !important; }
        button[data-baseweb="tab"][aria-selected="true"] { border-bottom: 2px solid #0066FF !important; }
        div[data-baseweb="tab-highlight"] { background-color: #0066FF !important; }
        div[data-testid="stAlert"],
    div[data-testid="stAlert"] > div {
        background-color: #E6F0FF !important;
        border-color: #0066FF !important;
        color: #003D99 !important;
    }
    div[data-testid="stAlert"] p,
    div[data-testid="stAlert"] span,
    div[data-testid="stAlert"] div {
        color: #003D99 !important;
    }

    section[data-testid="stFileUploaderDropzone"],
    div[data-testid="stFileUploadDropzone"] {
        background-color: #FFFFFF !important;
        border: 1.5px dashed #94A3B8 !important;
        color: #1C1E21 !important;
    }
    section[data-testid="stFileUploaderDropzone"] *,
    div[data-testid="stFileUploadDropzone"] * {
        color: #1C1E21 !important;
    }
    section[data-testid="stFileUploaderDropzone"] button {
        background-color: #FFFFFF !important;
        color: #1C1E21 !important;
        border: 1px solid #CBD5E1 !important;
    }

    div[data-baseweb="select"] > div,
    div[data-baseweb="select"] > div > div,
    div[data-baseweb="select"] span,
    div[data-baseweb="select"] input {
        background-color: #FFFFFF !important;
        color: #1C1E21 !important;
    }
    div[data-baseweb="popover"],
    div[data-baseweb="popover"] > div,
    ul[data-baseweb="menu"],
    ul[data-baseweb="menu"] * {
        background-color: #FFFFFF !important;
        color: #1C1E21 !important;
    }

    ul[data-baseweb="menu"] li:hover,
    ul[data-baseweb="menu"] li[aria-selected="true"],
    ul[data-baseweb="menu"] li:hover *,
    ul[data-baseweb="menu"] li[aria-selected="true"] * {
        background-color: #E6F0FF !important;
        color: #0052CC !important;
    }
    [data-testid="stSelectboxVirtualDropdown"],
        [data-testid="stSelectboxVirtualDropdown"] > div,
        [data-testid="stSelectboxVirtualDropdown"] ul,
        [data-testid="stSelectboxVirtualDropdown"] li,
        ul[role="listbox"],
        li[role="option"] {
            background-color: #FFFFFF !important;
            color: #1C1E21 !important;
        }

        [data-testid="stSelectboxVirtualDropdown"] li:hover,
        [data-testid="stSelectboxVirtualDropdown"] li[aria-selected="true"],
        li[role="option"]:hover,
        li[role="option"][aria-selected="true"] {
            background-color: #E6F0FF !important;
            color: #0052CC !important;
        }

        div[data-baseweb="select"] > div,
        div[data-baseweb="select"] > div > div,
        div[data-baseweb="select"] input,
        div[data-baseweb="select"] [data-testid="stMarkdownContainer"] p {
            background-color: #FFFFFF !important;
            color: #1C1E21 !important;
        }
    /* Fix Tooltip and Uploader File Name Text Visibility */
    [data-testid="stTooltipContent"],
    [data-testid="stTooltipContent"] * {
        color: #1C1E21 !important;
    }
    
    /* BULLETPROOF FILE PILL OVERRIDE (Targeting raw HTML tags) */
    div[data-testid="stFileUploader"] ul li,
    div[data-testid="stFileUploader"] ul li div {
        background-color: #F8FAFC !important;
    }
    div[data-testid="stFileUploader"] ul li p,
    div[data-testid="stFileUploader"] ul li small,
    div[data-testid="stFileUploader"] ul li svg {
        color: #1C1E21 !important;
        fill: #1C1E21 !important;
        background-color: transparent !important;
    }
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
    custom_df = st.session_state.get("custom_drugs_df")
    raw_pred = predict_synergy(drug_1, drug_2, custom_df=custom_df)
    zip_score = extract_zip_score(raw_pred)
    raw_features_df = get_top_features(drug_1, drug_2, custom_df=custom_df)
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
    """Render a full-width horizontal SHAP impact bar chart customized for a crisp light mode."""
    plot_df = df.head(top_n).iloc[::-1].copy()
    labels = [
        f"{row['drug_name']} · {row['Gene Label']}  |  {row['biological_pathway']}"
        for _, row in plot_df.iterrows()
    ]
    values = plot_df[shap_col].astype(float).tolist()
    
    # Dark Neon Blue for positive synergy, Muted Slate Grey for negative
    colors = ["#0066FF" if v >= 0 else "#94A3B8" for v in values]

    fig, ax = plt.subplots(figsize=(11.5, max(3.6, len(plot_df) * 0.43)), dpi=150)
    
    # Crisp white chart backgrounds to match the CSS cards
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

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
            color="#1C1E21",  # Dark Charcoal for bar text
            fontweight="700",
        )

    ax.axvline(0, color="#E2E8F0", linewidth=1.2)
    ax.set_yticks(list(y_pos))
    ax.set_yticklabels(labels, fontsize=8.8, color="#1C1E21")
    ax.set_xlim(-max_abs * 1.25, max_abs * 1.25)
    ax.set_xlabel("SHAP Impact on Symmetry-Averaged ZIP Score", fontsize=9, color="#4A5568", labelpad=8)
    
    ax.set_title(
        f"Top {len(plot_df)} Gene-Level SHAP Contributions & Mapped Biological Pathways",
        fontsize=10.5,
        fontweight="700",
        color="#111315",
        loc="left",
        pad=12,
    )

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#E2E8F0")
    ax.spines["bottom"].set_color("#E2E8F0")
    ax.tick_params(axis="x", colors="#4A5568", labelsize=8.5)
    ax.tick_params(axis="y", length=0)
    
    # Soft grid lines
    ax.grid(axis="x", linestyle="--", alpha=0.6, color="#E2E8F0")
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
# 3.5. HERO LANDING SCREEN (Helix & Chemical Structure Theme)
# ==============================================================================
st.session_state.setdefault("entered_app", False)

if not st.session_state["entered_app"]:
    st.markdown("""
<style>
.block-container { max-width: 1120px !important; padding-top: 3.5rem !important; }
.hero-card {
background-color: #FFFFFF;
border-radius: 18px;
padding: 3.75rem 4rem;
box-shadow: 0 20px 45px rgba(15, 23, 42, 0.06);
position: relative;
overflow: hidden;
border: 1px solid #E2E8F0;
margin-bottom: 1.75rem;
min-height: 410px;
}
.hero-badge {
background-color: #001A66;
color: #FFFFFF !important;
font-size: 0.72rem;
font-weight: 700;
padding: 7px 16px;
border-radius: 999px;
display: inline-block;
margin-bottom: 1.35rem;
letter-spacing: 0.06em;
text-transform: uppercase;
}
.hero-title {
font-size: 3.35rem;
color: #111827 !important;
font-weight: 800;
line-height: 1.08;
margin: 0 0 1.15rem 0;
letter-spacing: -0.025em;
}
.hero-subtitle {
font-size: 1.08rem;
color: #334155 !important;
line-height: 1.58;
margin: 0 0 1.25rem 0;
max-width: 95%;
}
.hero-group {
font-size: 0.9rem;
font-weight: 700;
letter-spacing: 0.08em;
color: #0033CC !important;
margin-top: 0.25rem;
}
</style>

<div class="hero-card">
<svg width="540" height="440" viewBox="0 0 540 440" style="position: absolute; right: 0; top: 0; pointer-events: none;" xmlns="http://www.w3.org/2000/svg">
<defs>
<linearGradient id="helixStrandA" x1="0%" y1="100%" x2="100%" y2="0%">
<stop offset="0%" stop-color="#001A66" />
<stop offset="50%" stop-color="#0033CC" />
<stop offset="100%" stop-color="#001A66" />
</linearGradient>
<linearGradient id="helixStrandB" x1="0%" y1="100%" x2="100%" y2="0%">
<stop offset="0%" stop-color="#0033CC" />
<stop offset="50%" stop-color="#1E3A8A" />
<stop offset="100%" stop-color="#001A66" />
</linearGradient>
</defs>

<!-- Upper-Left Chemical Ring & Substituents (Clear of Helix) -->
<g stroke="#334155" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" fill="none">
<polygon points="212,92 240,76 268,92 268,124 240,140 212,124" />
<line x1="240" y1="83" x2="261" y2="95" stroke="#64748B" stroke-width="1.6" />
<line x1="219" y1="120" x2="240" y2="132" stroke="#64748B" stroke-width="1.6" />
<line x1="262" y1="120" x2="262" y2="97" stroke="#64748B" stroke-width="1.6" />
<line x1="212" y1="92" x2="186" y2="79" />
<line x1="212" y1="124" x2="185" y2="139" />
<line x1="240" y1="140" x2="240" y2="168" />
<line x1="268" y1="92" x2="290" y2="72" />
<line x1="290" y1="72" x2="290" y2="38" />
<line x1="290" y1="72" x2="316" y2="84" />
<line x1="316" y1="84" x2="338" y2="63" />
<line x1="316" y1="84" x2="338" y2="109" />
<line x1="268" y1="124" x2="296" y2="137" />
</g>
<circle cx="186" cy="79" r="5.5" fill="#475569" />
<circle cx="185" cy="139" r="5" fill="#FFFFFF" stroke="#001A66" stroke-width="2.2" />
<circle cx="240" cy="168" r="6" fill="#FFFFFF" stroke="#001A66" stroke-width="2.2" />
<circle cx="290" cy="72" r="6.5" fill="#001A66" />
<circle cx="290" cy="38" r="5" fill="#FFFFFF" stroke="#334155" stroke-width="2" />
<circle cx="338" cy="63" r="4.5" fill="#334155" />
<circle cx="338" cy="109" r="6" fill="#FFFFFF" stroke="#001A66" stroke-width="2.2" />
<circle cx="296" cy="137" r="6" fill="#94A3B8" stroke="#334155" stroke-width="1.8" />

<!-- Diagonal Double Helix (Positioned cleanly from bottom-left to top-right) -->
<g transform="translate(412, 222) rotate(-28)">
<!-- Base-Pair Rungs Connecting Strand A & Strand B -->
<g stroke-linecap="round" stroke-width="3.6">
<line x1="-38" y1="-215" x2="38" y2="-215" stroke="#001A66" />
<line x1="-45" y1="-197" x2="45" y2="-197" stroke="#64748B" />
<line x1="-46" y1="-179" x2="46" y2="-179" stroke="#0033CC" />
<line x1="-41" y1="-161" x2="41" y2="-161" stroke="#64748B" />
<line x1="-31" y1="-143" x2="31" y2="-143" stroke="#001A66" />
<line x1="-17" y1="-125" x2="17" y2="-125" stroke="#64748B" />
<line x1="17" y1="-92" x2="-17" y2="-92" stroke="#0033CC" />
<line x1="31" y1="-74" x2="-31" y2="-74" stroke="#64748B" />
<line x1="41" y1="-56" x2="-41" y2="-56" stroke="#001A66" />
<line x1="46" y1="-38" x2="-46" y2="-38" stroke="#64748B" />
<line x1="45" y1="-20" x2="-45" y2="-20" stroke="#0033CC" />
<line x1="38" y1="18" x2="-38" y2="18" stroke="#64748B" />
<line x1="25" y1="36" x2="-25" y2="36" stroke="#001A66" />
<line x1="8" y1="54" x2="-8" y2="54" stroke="#64748B" />
<line x1="-25" y1="90" x2="25" y2="90" stroke="#0033CC" />
<line x1="-38" y1="108" x2="38" y2="108" stroke="#64748B" />
<line x1="-45" y1="126" x2="45" y2="126" stroke="#001A66" />
<line x1="-46" y1="144" x2="46" y2="144" stroke="#64748B" />
<line x1="-41" y1="162" x2="41" y2="162" stroke="#0033CC" />
<line x1="-31" y1="180" x2="31" y2="180" stroke="#64748B" />
<line x1="-17" y1="198" x2="17" y2="198" stroke="#001A66" />
</g>

<!-- Strand A Backbone -->
<path d="M -29 -235 C -46 -210, -48 -158, -20 -128 C 12 -92, 46 -60, 46 0 C 46 60, 12 92, -20 128 C -48 158, -46 210, -29 235" fill="none" stroke="url(#helixStrandA)" stroke-width="7.2" stroke-linecap="round" />
<path d="M -29 -235 C -46 -210, -48 -158, -20 -128 C 12 -92, 46 -60, 46 0 C 46 60, 12 92, -20 128 C -48 158, -46 210, -29 235" fill="none" stroke="#FFFFFF" stroke-width="1.8" stroke-linecap="round" opacity="0.6" />

<!-- Strand B Backbone -->
<path d="M 29 -235 C 46 -210, 48 -158, 20 -128 C -12 -92, -46 -60, -46 0 C -46 60, -12 92, 20 128 C 48 158, 46 210, 29 235" fill="none" stroke="url(#helixStrandB)" stroke-width="7.2" stroke-linecap="round" />
<path d="M 29 -235 C 46 -210, 48 -158, 20 -128 C -12 -92, -46 -60, -46 0 C -46 60, -12 92, 20 128 C 48 158, 46 210, 29 235" fill="none" stroke="#FFFFFF" stroke-width="1.8" stroke-linecap="round" opacity="0.6" />
</g>

<!-- Lower-Right Chemical Ring & Substituents (Clear of Helix) -->
<g stroke="#334155" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" fill="none">
<polygon points="418,342 443,328 468,342 468,371 443,385 418,371" />
<line x1="443" y1="334" x2="461" y2="345" stroke="#64748B" stroke-width="1.6" />
<line x1="424" y1="368" x2="443" y2="379" stroke="#64748B" stroke-width="1.6" />
<line x1="418" y1="342" x2="395" y2="329" />
<line x1="418" y1="371" x2="394" y2="385" />
<line x1="468" y1="342" x2="491" y2="326" />
<line x1="491" y1="326" x2="491" y2="299" />
<line x1="491" y1="326" x2="516" y2="336" />
<line x1="468" y1="371" x2="493" y2="387" />
<line x1="443" y1="385" x2="443" y2="412" />
</g>
<circle cx="395" cy="329" r="5" fill="#475569" />
<circle cx="394" cy="385" r="6" fill="#FFFFFF" stroke="#001A66" stroke-width="2.2" />
<circle cx="491" cy="299" r="5.5" fill="#FFFFFF" stroke="#334155" stroke-width="2" />
<circle cx="516" cy="336" r="5" fill="#0033CC" />
<circle cx="493" cy="387" r="5.5" fill="#94A3B8" stroke="#334155" stroke-width="1.8" />
<circle cx="443" cy="412" r="6" fill="#FFFFFF" stroke="#001A66" stroke-width="2.2" />
<circle cx="402" cy="425" r="5.5" fill="#FFFFFF" stroke="#001A66" stroke-width="2.2" />
</svg>

<div style="position: relative; z-index: 1; max-width: 58%;">
<div class="hero-badge">COMPUTATIONAL ONCOLOGY · EXPLAINABLE AI PLATFORM</div>
<h1 class="hero-title">Drug Synergy<br>Prediction (DRS)</h1>
<p class="hero-subtitle">Predicting combinatorial anticancer drug synergy and identifying optimal therapeutic pairings using LINCS gene expression data and advanced computational models.</p>
<div class="hero-group">GROUP(G1451)</div>
</div>
</div>
""", unsafe_allow_html=True)

    btn_col1, _ = st.columns([1.15, 4])
    with btn_col1:
        if st.button("Enter Platform", type="primary", use_container_width=True):
            st.session_state["entered_app"] = True
            st.rerun()

    st.stop()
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
st.session_state.setdefault("custom_drugs_df", pd.DataFrame())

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

                # Check for duplicates against base catalog and current session custom drugs
                known_names = set(existing_df["DRUG_NAME_LOWER"].astype(str).str.strip().str.lower())
                if not st.session_state["custom_drugs_df"].empty:
                    known_names.update(
                        st.session_state["custom_drugs_df"]["DRUG_NAME_LOWER"].astype(str).str.strip().str.lower()
                    )

                new_drugs = user_df[~user_df["DRUG_NAME_LOWER"].isin(known_names)].copy()

                if not new_drugs.empty:
                    try:
                        new_drugs = new_drugs[existing_df.columns]

                        # Store only in session state (resets automatically on page refresh)
                        current_custom_df = st.session_state["custom_drugs_df"]
                        if current_custom_df.empty:
                            updated_custom_df = new_drugs.copy()
                        else:
                            updated_custom_df = pd.concat(
                                [current_custom_df, new_drugs], ignore_index=True
                            ).drop_duplicates(subset=["DRUG_NAME_LOWER"], keep="last")

                        st.session_state["custom_drugs_df"] = updated_custom_df
                        st.session_state["custom_uploaded_names"].update(
                            new_drugs["DRUG_NAME_LOWER"].astype(str).tolist()
                        )
                        st.session_state["last_uploaded_key"] = file_key
                        st.session_state["upload_success_msg"] = (
                            f"Successfully loaded {len(new_drugs)} custom drug(s) for this session!"
                        )
                        st.rerun()

                    except KeyError:
                        st.error("Upload failed: The uploaded CSV is missing required gene columns.")
                else:
                    st.session_state["last_uploaded_key"] = file_key
                    st.info("No new drugs found. They are already available.")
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

def swap_selected_drugs():
    d1_curr = st.session_state.get("selected_drug_1")
    d2_curr = st.session_state.get("selected_drug_2")
    st.session_state["selected_drug_1"] = d2_curr
    st.session_state["selected_drug_2"] = d1_curr
    if d1_curr and d2_curr and d1_curr != d2_curr:
        try:
            run_combination_analysis(d2_curr, d1_curr)
        except Exception as exc:
            st.session_state["swap_error_msg"] = f"Backend execution error: {exc}"

if "swap_error_msg" in st.session_state:
    st.error(st.session_state.pop("swap_error_msg"))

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
    st.button(
        "⇄",
        key="swap_drugs_btn",
        type="secondary",
        help="Swap Drug 1 & Drug 2 to verify symmetry invariance",
        width="stretch",
        on_click=swap_selected_drugs,
    )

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
                backend_fig = explain_synergy(
            d1,
            d2,
            custom_df=st.session_state.get("custom_drugs_df"),
        )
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