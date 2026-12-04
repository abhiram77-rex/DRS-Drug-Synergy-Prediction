"""
DRS - Drug Synergy Prediction: SHAP explainability engine.

explain_synergy(drug1, drug2) returns symmetry-averaged SHAP values that
line up with the FORWARD feature vector [drug1 | drug2].

Why the half-swap matters:
    forward vector = [d1_f1 .. d1_fn | d2_f1 .. d2_fn]
    reverse vector = [d2_f1 .. d2_fn | d1_f1 .. d1_fn]
SHAP position i in the reverse run belongs to a different drug than
position i in the forward run. Swapping the two halves of the reverse
SHAP array puts every value back under the same drug/feature as the
forward array, so the two can be averaged element-wise.
"""

from __future__ import annotations


import sys
from functools import lru_cache
from pathlib import Path
from typing import List, NamedTuple

import numpy as np
import pandas as pd
import shap

# Make "src.*" importable whether this runs from the repo root, from src/,
# or as a script.
_PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from src.prediction.predictor import (  # noqa: E402
    build_pair_vectors,
    feature_layout,
    load_feature_names,
    load_model,
)
from src.explainability.biological_mapping import append_biological_context

class SynergyExplanation(NamedTuple):
    """Unpacks like a tuple: base, shap_vals, features, names = explain_synergy(...)"""
    base_value: float
    shap_values: np.ndarray      # shape (n_features,)
    feature_vector: np.ndarray   # forward vector, shape (n_features,)
    feature_names: List[str]


@lru_cache(maxsize=1)
def get_explainer() -> shap.TreeExplainer:
    """Initialise the TreeExplainer once and reuse it."""
    return shap.TreeExplainer(load_model())


def _as_scalar(value) -> float:
    """expected_value can be a scalar or a 1-element array depending on SHAP version."""
    return float(np.asarray(value).reshape(-1)[0])


def align_reverse_shap(reverse_shap: np.ndarray) -> np.ndarray:
    """
    Swap the drug halves of a reverse-run SHAP array so it lines up with the
    forward run: the value at Drug1_g moves to Drug2_g and vice versa.
    Matched by feature NAME; for the [Drug1_* | Drug2_*] layout this is
    identical to swapping the first and second halves of the array.
    """
    reverse_shap = np.asarray(reverse_shap).reshape(-1)
    _, _, partner_idx = feature_layout()
    if reverse_shap.shape[0] != partner_idx.shape[0]:
        raise ValueError(
            f"SHAP array has {reverse_shap.shape[0]} values but the model "
            f"has {partner_idx.shape[0]} features."
        )
    return reverse_shap[partner_idx]


def explain_synergy(
    drug1: str,
    drug2: str,
    custom_df: pd.DataFrame | None = None,
) -> SynergyExplanation:
    """
    Symmetry-averaged SHAP explanation for a drug pair.

    Returns (in order): base_value, shap_values (aligned to the forward
    vector), feature_vector (forward [drug1 | drug2]), feature_names.
    base_value + shap_values.sum() equals predict_synergy(drug1, drug2).
    """
    explainer = get_explainer()
    fwd_df, rev_df = build_pair_vectors(drug1, drug2, custom_df=custom_df)

    forward_shap = np.asarray(explainer.shap_values(fwd_df)).reshape(-1)
    reverse_shap = np.asarray(explainer.shap_values(rev_df)).reshape(-1)

    averaged_shap = (forward_shap + align_reverse_shap(reverse_shap)) / 2.0

    return SynergyExplanation(
        base_value=_as_scalar(explainer.expected_value),
        shap_values=averaged_shap,
        feature_vector=fwd_df.to_numpy(dtype=np.float32).reshape(-1),
        feature_names=load_feature_names(),
    )


def get_top_features(
    drug1: str,
    drug2: str,
    n: int = 10,
    custom_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """
    The n features with the largest |SHAP| for a drug pair, as a table ready
    for st.dataframe / charts. Columns:
        rank, feature, drug ("Drug 1"/"Drug 2"), drug_name, gene_id,
        shap_value (positive raises the predicted score, negative lowers it),
        feature_value
    """
    if not isinstance(n, int) or n < 1:
        raise ValueError("n must be a positive whole number.")

    _, shap_vals, feature_vals, names = explain_synergy(
        drug1,
        drug2,
        custom_df=custom_df,
    )
    top = np.argsort(np.abs(shap_vals))[::-1][:n]

    rows = []
    for rank, i in enumerate(top, start=1):
        prefix, gene_id = names[i].split("_", 1)   # "Drug1_821" -> "Drug1", "821"
        is_first = prefix == "Drug1"
        rows.append({
            "rank": rank,
            "feature": names[i],
            "drug": "Drug 1" if is_first else "Drug 2",
            "drug_name": drug1 if is_first else drug2,
            "gene_id": gene_id,
            "shap_value": float(shap_vals[i]),
            "feature_value": float(feature_vals[i]),
        })
    final_df = pd.DataFrame(rows)
    final_df = append_biological_context(final_df)
    return final_df

if __name__ == "__main__":
    # Quick smoke test:  python src/evaluation/explainability.py
    from src.prediction.predictor import get_available_drugs, predict_synergy

    drugs = get_available_drugs()
    a, b = drugs[0], drugs[1]

    base, vals, feats, names = explain_synergy(a, b)
    pred = predict_synergy(a, b)

    print(f"Pair: {a} + {b}")
    print(f"Base value:            {base:.4f}")
    print(f"Base + sum(SHAP):      {base + vals.sum():.4f}")
    print(f"predict_synergy():     {pred:.4f}")
    assert abs((base + vals.sum()) - pred) < 1e-3, "SHAP additivity check failed!"
    print("Additivity check passed.\n")

    print("Top 10 features with Biological Mapping:")
    print(get_top_features(a, b, n=10).to_string())