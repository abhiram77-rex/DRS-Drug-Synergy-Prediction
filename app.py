import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import time

# ==============================================================================
# 0. PAGE CONFIGURATION (Must be the first Streamlit command)
# ==============================================================================
st.set_page_config(
    page_title="DRS | Drug Synergy Prediction",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ==============================================================================
# 1. MOCK BACKEND INTEGRATION
# Swap these dummy functions with the real imports once your teammate merges:
# from src.prediction.predictor import get_available_drugs, predict_synergy
# from src.evaluation.explainability import explain_synergy
# ==============================================================================

def get_available_drugs() -> list[str]:
    """Mock drug compound library."""
    return [
        "Olaparib (PARP Inhibitor)",
        "Vorinostat (HDAC Inhibitor)",
        "Trametinib (MEK1/2 Inhibitor)",
        "Venetoclax (BCL-2 Inhibitor)",
        "Alpelisib (PI3Kα Inhibitor)",
        "Palbociclib (CDK4/6 Inhibitor)",
        "Erlotinib (EGFR Inhibitor)",
        "Bortezomib (Proteasome Inhibitor)",
    ]


def predict_synergy(drug_a: str, drug_b: str, cell_line: str = "A549") -> dict:
    """Mock XGBoost inference engine (R² = 0.8308)."""
    # Deterministic pseudo-random seed based on pair selection for realistic UI testing
    seed = sum(ord(c) for c in f"{drug_a}_{drug_b}_{cell_line}")
    rng = np.random.default_rng(seed)

    zip_score = round(float(rng.uniform(-8.5, 24.8)), 2)
    confidence = round(float(rng.uniform(0.84, 0.96)), 3)

    if zip_score > 10.0:
        classification = "Synergistic"
    elif zip_score < -10.0:
        classification = "Antagonistic"
    else:
        classification = "Additive"

    raw_features = pd.DataFrame({
        "Feature": [
            "Tanimoto_Morgan_Similarity",
            "Target_Pathway_Overlap_Score",
            "DrugA_IC50_uM",
            "DrugB_IC50_uM",
            "CellLine_TP53_Mutation_Status",
            "PPI_Network_Shortest_Path",
        ],
        "Value": [
            round(float(rng.uniform(0.12, 0.68)), 4),
            round(float(rng.uniform(0.05, 0.92)), 4),
            round(float(rng.uniform(0.01, 4.50)), 3),
            round(float(rng.uniform(0.05, 6.20)), 3),
            int(rng.integers(0, 2)),
            int(rng.integers(1, 5)),
        ],
    })

    return {
        "drug_a": drug_a,
        "drug_b": drug_b,
        "cell_line": cell_line,
        "zip_score": zip_score,
        "classification": classification,
        "confidence": confidence,
        "model_r2": 0.8308,
        "raw_features": raw_features,
    }


def explain_synergy(drug_a: str, drug_b: str, zip_score: float):
    """Mock SHAP biological waterfall plot generator."""
    seed = sum(ord(c) for c in f"{drug_a}_{drug_b}")
    rng = np.random.default_rng(seed)

    features = [
        "Baseline Expected Value E[f(x)]",
        "PI3K/AKT/mTOR Pathway Co-targeting",
        "Morgan Fingerprint Bit #1024",
        "Cell Line Basal Transcriptome",
        "Apoptotic Priming Index (BH3)",
        "Drug A Solvation Energy",
        "PPI Shortest Path Distance",
    ]
    base_val = 2.40
    # Adjust contributions so they sum cleanly to the predicted zip_score
    raw_contribs = rng.uniform(-4.5, 6.5, size=len(features) - 1)
    scale = (zip_score - base_val) / np.sum(raw_contribs)
    contribs = raw_contribs * scale

    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=150)
    fig.patch.set_facecolor("#FFFFFF")
    ax.set_facecolor("#FFFFFF")

    y_pos = np.arange(len(features))
    cumulative = base_val

    for i, feat in enumerate(features):
        if i == 0:
            ax.barh(i, base_val, color="#94A3B8", height=0.55, edgecolor="none")
            ax.text(base_val + 0.3, i, f"{base_val:.2f}", va="center", fontsize=8.5, color="#475569")
        else:
            val = contribs[i - 1]
            color = "#0D9488" if val >= 0 else "#6366F1"  # Muted Teal (+) / Muted Indigo (-)
            start = cumulative if val >= 0 else cumulative + val
            ax.barh(i, abs(val), left=start, color=color, height=0.55, edgecolor="none")
            sign = "+" if val >= 0 else ""
            label_x = max(cumulative, cumulative + val) + 0.3
            ax.text(label_x, i, f"{sign}{val:.2f}", va="center", fontsize=8.5, color="#334155")
            cumulative += val

    ax.axvline(zip_score, color="#CBD5E1", linestyle="--", linewidth=1)
    ax.set_yticks(y_pos)
    ax.set_yticklabels(features, fontsize=9, color="#334155")
    ax.invert_yaxis()
    ax.set_xlabel("SHAP Contribution to ZIP Synergy Score", fontsize=9, color="#64748B", labelpad=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#E2E8F0")
    ax.spines["bottom"].set_color("#E2E8F0")
    ax.tick_params(axis="x", colors="#64748B", labelsize=8.5)
    ax.margins(x=0.18)
    plt.tight_layout()
    return fig


# ==============================================================================
# 2. CUSTOM CSS & TYPOGRAPHY (Minimalist Pure White + Slate/Teal/Indigo)
# ==============================================================================
st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600&display=swap');

        /* Global Pure White Canvas & Typography */
        html, body, [class*="css"], .stApp {
            background-color: #FFFFFF !important;
            color: #0F172A !important;
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
            font-weight: 400;
        }

        /* Strip default Streamlit header/footer clutter */
        #MainMenu, footer, header {visibility: hidden;}

        /* Generous Page Container Padding */
        .block-container {
            padding-top: 2.75rem !important;
            padding-bottom: 4rem !important;
            padding-left: 4.5rem !important;
            padding-right: 4.5rem !important;
            max-width: 1360px !important;
        }

        /* Editorial Header Typography (Light/Medium weights, no heavy bolding) */
        .drs-eyebrow {
            font-size: 0.75rem;
            font-weight: 500;
            letter-spacing: 0.08em;
            text-transform: uppercase;
            color: #0D9488;
            margin-bottom: 0.35rem;
        }
        .drs-title {
            font-size: 1.85rem;
            font-weight: 300;
            letter-spacing: -0.02em;
            color: #0F172A;
            margin: 0 0 0.4rem 0;
            line-height: 1.25;
        }
        .drs-subtitle {
            font-size: 0.95rem;
            font-weight: 300;
            color: #64748B;
            margin-bottom: 2rem;
            line-height: 1.5;
        }

        /* Secondary Faded Labels */
        .faded-label {
            font-size: 0.78rem;
            font-weight: 500;
            color: #64748B;
            letter-spacing: 0.02em;
            margin-bottom: 0.25rem;
        }
        .faded-caption {
            font-size: 0.82rem;
            font-weight: 300;
            color: #94A3B8;
        }

        /* Custom Metric Card Styling */
        .metric-card {
            background-color: #F8FAFC;
            border: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 1.5rem 1.75rem;
            transition: border-color 0.2s ease;
        }
        .metric-card:hover {
            border-color: #CBD5E1;
        }
        .metric-value {
            font-size: 2.65rem;
            font-weight: 300;
            letter-spacing: -0.03em;
            color: #0F172A;
            line-height: 1.1;
            margin: 0.4rem 0;
        }
        .badge-synergy {
            display: inline-block;
            padding: 0.2rem 0.65rem;
            font-size: 0.75rem;
            font-weight: 500;
            border-radius: 999px;
            background-color: #CCFBF1;
            color: #0F766E;
        }
        .badge-additive {
            display: inline-block;
            padding: 0.2rem 0.65rem;
            font-size: 0.75rem;
            font-weight: 500;
            border-radius: 999px;
            background-color: #F1F5F9;
            color: #475569;
        }
        .badge-antagonistic {
            display: inline-block;
            padding: 0.2rem 0.65rem;
            font-size: 0.75rem;
            font-weight: 500;
            border-radius: 999px;
            background-color: #E0E7FF;
            color: #4338CA;
        }

        /* Subtle Selectbox & Button Styling */
        div[data-baseweb="select"] > div {
            background-color: #FFFFFF !important;
            border: 1px solid #CBD5E1 !important;
            border-radius: 8px !important;
            font-weight: 400 !important;
            color: #0F172A !important;
        }
        .stButton > button {
            background-color: #0F172A !important;
            color: #FFFFFF !important;
            border: none !important;
            border-radius: 8px !important;
            padding: 0.6rem 1.5rem !important;
            font-weight: 400 !important;
            font-size: 0.9rem !important;
            letter-spacing: 0.01em;
            width: 100%;
            margin-top: 1.55rem;
        }
        .stButton > button:hover {
            background-color: #1E293B !important;
        }

        /* Clean Tabs */
        .stTabs [data-baseweb="tab-list"] {
            gap: 2rem;
            border-bottom: 1px solid #E2E8F0;
            margin-bottom: 1.5rem;
        }
        .stTabs [data-baseweb="tab"] {
            font-weight: 400 !important;
            font-size: 0.92rem !important;
            color: #64748B !important;
            padding-bottom: 0.75rem !important;
        }
        .stTabs [aria-selected="true"] {
            color: #0F172A !important;
            font-weight: 500 !important;
            border-bottom: 2px solid #0D9488 !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# 3. HEADER SECTION
# ==============================================================================
with st.container():
    st.markdown('<div class="drs-eyebrow">Computational Oncology · Combination Therapy</div>', unsafe_allow_html=True)
    st.markdown('<h1 class="drs-title">Drug Synergy Prediction Studio</h1>', unsafe_allow_html=True)
    st.markdown(
        '<p class="drs-subtitle">Evaluate combinatorial drug interactions using validated XGBoost ZIP scoring '
        '(R² = 0.8308) and inspect pathway-level SHAP feature attributions.</p>',
        unsafe_allow_html=True,
    )

# ==============================================================================
# 4. COMPOUND SELECTION BAR
# ==============================================================================
drugs = get_available_drugs()

with st.container():
    col_drug1, col_drug2, col_action = st.columns([2.2, 2.2, 1.1], gap="large")

    with col_drug1:
        st.markdown('<div class="faded-label">Primary Agent (Drug A)</div>', unsafe_allow_html=True)
        drug_a = st.selectbox(
            "Primary Agent",
            options=drugs,
            index=0,
            label_visibility="collapsed",
        )

    with col_drug2:
        st.markdown('<div class="faded-label">Secondary Agent (Drug B)</div>', unsafe_allow_html=True)
        drug_b = st.selectbox(
            "Secondary Agent",
            options=drugs,
            index=2,
            label_visibility="collapsed",
        )

    with col_action:
        run_clicked = st.button("Compute Synergy")

st.markdown("<div style='height: 1.75rem;'></div>", unsafe_allow_html=True)

# Prevent identical compound pairing
if drug_a == drug_b:
    st.info("Select two distinct compounds to evaluate combinatorial synergy.")
    st.stop()

# Run inference (executes automatically on initial load and updates on selection/click)
if run_clicked or "last_result" not in st.session_state or (
    st.session_state["last_result"]["drug_a"] != drug_a
    or st.session_state["last_result"]["drug_b"] != drug_b
):
    with st.spinner("Evaluating molecular descriptors and pathway interactions..."):
        time.sleep(0.15)
        st.session_state["last_result"] = predict_synergy(drug_a, drug_b)

result = st.session_state["last_result"]

# ==============================================================================
# 5. MAIN WORKSPACE TABS
# ==============================================================================
tab_pred, tab_shap = st.tabs(["Prediction Engine", "Biological Explanations"])

# --- TAB 1: PREDICTION ENGINE ---
with tab_pred:
    with st.container():
        m_col1, m_col2, m_col3 = st.columns([1.4, 1.1, 1.1], gap="large")

        badge_class = {
            "Synergistic": "badge-synergy",
            "Additive": "badge-additive",
            "Antagonistic": "badge-antagonistic",
        }[result["classification"]]

        with m_col1:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="faded-label">Predicted ZIP Synergy Score</div>
                    <div class="metric-value">{result['zip_score']:+.2f}</div>
                    <span class="{badge_class}">{result['classification']} Interaction</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with m_col2:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="faded-label">Model Validation Fit</div>
                    <div class="metric-value">{result['model_r2']:.4f}</div>
                    <div class="faded-caption">XGBoost Regressor R²</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with m_col3:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="faded-label">Prediction Confidence</div>
                    <div class="metric-value">{result['confidence'] * 100:.1f}%</div>
                    <div class="faded-caption">Ensemble tree consensus</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height: 1.5rem;'></div>", unsafe_allow_html=True)

    # Interpretation Guide & Raw Data Expander
    with st.container():
        st.markdown(
            '<div class="faded-caption" style="margin-bottom: 1rem;">'
            'Zero Interaction Potency (ZIP) thresholds: Scores greater than +10.0 indicate pharmacological synergy; '
            'scores between -10.0 and +10.0 indicate additive response; scores below -10.0 indicate antagonism.'
            '</div>',
            unsafe_allow_html=True,
        )

        with st.expander("Inspect Raw Molecular & Feature Vector Data"):
            st.dataframe(
                result["raw_features"],
                use_container_width=True,
                hide_index=True,
            )

# --- TAB 2: BIOLOGICAL EXPLANATIONS ---
with tab_shap:
    with st.container():
        shap_left, shap_right = st.columns([2.3, 1.0], gap="large")

        with shap_left:
            st.markdown('<div class="faded-label">SHAP Waterfall Attribution</div>', unsafe_allow_html=True)
            st.markdown(
                '<div class="faded-caption" style="margin-bottom: 1rem;">'
                'Marginal feature contributions shifting the prediction from the baseline expectation E[f(x)].'
                '</div>',
                unsafe_allow_html=True,
            )
            fig = explain_synergy(drug_a, drug_b, result["zip_score"])
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

        with shap_right:
            st.markdown(
                """
                <div class="metric-card">
                    <div class="faded-label">Attribution Legend</div>
                    <p style="font-size: 0.85rem; color: #334155; font-weight: 300; line-height: 1.6; margin-top: 0.75rem;">
                        <span style="color: #0D9488; font-weight: 500;">● Soft Teal</span> bars denote molecular or pathway features pushing the combination toward higher synergy.
                    </p>
                    <p style="font-size: 0.85rem; color: #334155; font-weight: 300; line-height: 1.6; margin-bottom: 0;">
                        <span style="color: #4F46E5; font-weight: 500;">● Muted Indigo</span> bars denote features exerting an antagonistic or dampening effect on the ZIP score.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    with st.expander("Preview Raw SHAP Attribution Table"):
        st.dataframe(
            pd.DataFrame({
                "Pair": [f"{drug_a} + {drug_b}"],
                "Baseline_E_fx": [2.40],
                "Predicted_ZIP": [result["zip_score"]],
                "Net_SHAP_Delta": [round(result["zip_score"] - 2.40, 2)],
            }),
            use_container_width=True,
            hide_index=True,
        )