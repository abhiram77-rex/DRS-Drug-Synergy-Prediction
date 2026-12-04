"""
DRS - Drug Synergy Prediction: inference engine.

Loads the trained XGBoost model and the per-drug feature table, and exposes:
- get_available_drugs()            -> sorted list of drug names
- predict_synergy(drug1, drug2)    -> symmetry-averaged ZIP score (float)

Model input layout (from models/feature_names.json, 24,656 features):
    [Drug1_<gene> ... | Drug2_<gene> ...]
Each value is looked up BY NAME: "Drug1_5720" = drug1's value in CSV column
"5720", "Drug2_5720" = drug2's value in that same column. This keeps the
input in exactly the training order, whatever order the CSV columns are in.

The model is not inherently symmetric, so we predict both orderings (A,B)
and (B,A) and average them: predict_synergy(A, B) == predict_synergy(B, A).
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb

# Paths resolved from this file's location (<repo>/src/prediction/predictor.py),
# so the code works no matter where Streamlit / pytest is run from.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_PATH = PROJECT_ROOT / "models" / "xgb_drs_model.json"
FEATURES_PATH = PROJECT_ROOT / "data" / "processed" / "drs_features.csv"
FEATURE_NAMES_PATH = PROJECT_ROOT / "models" / "feature_names.json"

DRUG1_PREFIX = "Drug1_"
DRUG2_PREFIX = "Drug2_"


# ---------------------------------------------------------------------------
# Cached loaders (each file is read once per process)
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def load_model() -> xgb.XGBRegressor:
    """Load the trained XGBoost regressor from JSON."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    model = xgb.XGBRegressor()
    model.load_model(str(MODEL_PATH))
    return model


@lru_cache(maxsize=1)
def load_features() -> pd.DataFrame:
    """Per-drug feature table. Index = drug name, columns = gene IDs."""
    if not FEATURES_PATH.exists():
        raise FileNotFoundError(
            f"Feature file not found: {FEATURES_PATH}\n"
            "data/processed/ is git-ignored - get drs_features.csv from the "
            "Project Lead and place it there."
        )
    df = pd.read_csv(FEATURES_PATH, index_col=0)
    df.index = df.index.astype(str).str.strip()
    df.columns = df.columns.astype(str).str.strip()
    return df[~df.index.duplicated(keep="first")]


@lru_cache(maxsize=1)
def load_feature_names() -> List[str]:
    """Pair-level feature names, in the exact order the model expects."""
    if FEATURE_NAMES_PATH.exists():
        with open(FEATURE_NAMES_PATH, "r", encoding="utf-8") as f:
            return list(json.load(f))
    booster_names = load_model().get_booster().feature_names
    if booster_names:
        return list(booster_names)
    raise FileNotFoundError(f"Feature names not found: {FEATURE_NAMES_PATH}")


@lru_cache(maxsize=1)
def feature_layout() -> Tuple[np.ndarray, List[str], np.ndarray]:
    """
    Parse feature names once.

    Returns:
        is_drug1     - bool array, True where the feature is a Drug1_* feature
        source_cols  - CSV column to read for each feature (name minus prefix)
        partner_idx  - for feature i (DrugK_g), the index of its mirror feature
                       (Drug{other}_g). For a [Drug1_* | Drug2_*] layout with
                       the same gene order in both halves, this is exactly a
                       swap of the first and second halves.
    """
    names = load_feature_names()
    is_drug1 = np.zeros(len(names), dtype=bool)
    source_cols: List[str] = []

    for i, name in enumerate(names):
        if name.startswith(DRUG1_PREFIX):
            is_drug1[i] = True
            source_cols.append(name[len(DRUG1_PREFIX):])
        elif name.startswith(DRUG2_PREFIX):
            source_cols.append(name[len(DRUG2_PREFIX):])
        else:
            raise ValueError(
                f"Unexpected feature name '{name}': expected prefix "
                f"'{DRUG1_PREFIX}' or '{DRUG2_PREFIX}'."
            )

    position = {name: i for i, name in enumerate(names)}
    partner_idx = np.empty(len(names), dtype=np.int64)
    for i, (d1, col) in enumerate(zip(is_drug1, source_cols)):
        mirror = (DRUG2_PREFIX if d1 else DRUG1_PREFIX) + col
        if mirror not in position:
            raise ValueError(
                f"Feature '{names[i]}' has no mirror feature '{mirror}'; "
                "symmetry averaging needs both."
            )
        partner_idx[i] = position[mirror]

    return is_drug1, source_cols, partner_idx


def _normalize_custom_features(
    custom_df: pd.DataFrame | None,
    expected_columns: pd.Index,
) -> pd.DataFrame | None:
    if custom_df is None or custom_df.empty:
        return None

    df = custom_df.copy()
    if "DRUG_NAME_LOWER" in df.columns and df.index.name != "DRUG_NAME_LOWER":
        df = df.set_index("DRUG_NAME_LOWER")

    df.index = df.index.astype(str).str.strip()
    df.columns = df.columns.astype(str).str.strip()
    df = df[~df.index.duplicated(keep="last")]

    common_cols = [c for c in expected_columns if c in df.columns]
    if not common_cols:
        return None
    return df[common_cols]


def get_features_table(custom_df: pd.DataFrame | None = None) -> pd.DataFrame:
    """Base cached feature table merged in-memory with optional custom session drugs."""
    base = load_features()
    custom = _normalize_custom_features(custom_df, base.columns)
    if custom is None:
        return base

    combined = pd.concat([base, custom], axis=0)
    combined = combined[~combined.index.duplicated(keep="last")]
    return combined


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _resolve_drug(name: str, custom_df: pd.DataFrame | None = None) -> str:
    """Return the exact index label for a drug (case-insensitive match)."""
    features = get_features_table(custom_df)
    key = str(name).strip()
    if key in features.index:
        return key
    lookup = {d.lower(): d for d in features.index}
    if key.lower() in lookup:
        return lookup[key.lower()]
    raise ValueError(
        f"Unknown drug '{name}'. Use get_available_drugs() to see valid names."
    )


def _drug_values(
    name: str,
    source_cols: List[str],
    custom_df: pd.DataFrame | None = None,
) -> np.ndarray:
    """One drug's values for every model feature column, in model order."""
    features = get_features_table(custom_df)
    missing = [c for c in dict.fromkeys(source_cols) if c not in features.columns]
    if missing:
        raise ValueError(
            f"{len(missing)} feature columns needed by the model are missing "
            f"from drs_features.csv (e.g. {missing[:5]}). CSV columns look "
            f"like {list(features.columns[:5])}."
        )
    row = features.loc[_resolve_drug(name, custom_df=custom_df), source_cols]
    return pd.to_numeric(row, errors="coerce").to_numpy(dtype=np.float32)


def build_pair_vectors(
    drug1: str,
    drug2: str,
    custom_df: pd.DataFrame | None = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Forward [drug1 | drug2] and reverse [drug2 | drug1] single-row DataFrames."""
    if _resolve_drug(drug1, custom_df=custom_df) == _resolve_drug(drug2, custom_df=custom_df):
        raise ValueError("Please choose two different drugs.")

    is_drug1, source_cols, _ = feature_layout()
    v1 = _drug_values(drug1, source_cols, custom_df=custom_df)
    v2 = _drug_values(drug2, source_cols, custom_df=custom_df)

    forward = np.where(is_drug1, v1, v2)   # Drug1_* <- drug1, Drug2_* <- drug2
    reverse = np.where(is_drug1, v2, v1)   # Drug1_* <- drug2, Drug2_* <- drug1

    names = load_feature_names()
    return (
        pd.DataFrame([forward], columns=names),
        pd.DataFrame([reverse], columns=names),
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------
def get_available_drugs() -> List[str]:
    """Sorted list of unique drug names available for prediction."""
    return sorted(load_features().index.unique().tolist())


def predict_synergy(
    drug1: str,
    drug2: str,
    custom_df: pd.DataFrame | None = None,
) -> float:
    """Symmetry-averaged ZIP synergy score for a drug pair."""
    model = load_model()
    fwd_df, rev_df = build_pair_vectors(drug1, drug2, custom_df=custom_df)
    forward_pred = float(model.predict(fwd_df)[0])
    reverse_pred = float(model.predict(rev_df)[0])
    return (forward_pred + reverse_pred) / 2.0


if __name__ == "__main__":
    # Quick smoke test:  python src/prediction/predictor.py
    is_d1, _, partner = feature_layout()
    n = len(is_d1)
    half_swap = np.concatenate([np.arange(n // 2, n), np.arange(n // 2)])
    print(f"{n} model features ({is_d1.sum()} Drug1_, {(~is_d1).sum()} Drug2_)")
    print(f"Halves in matching gene order (plain half-swap valid): "
          f"{np.array_equal(partner, half_swap)}")

    drugs = get_available_drugs()
    print(f"{len(drugs)} drugs loaded. First 5: {drugs[:5]}")
    if len(drugs) >= 2:
        a, b = drugs[0], drugs[1]
        ab, ba = predict_synergy(a, b), predict_synergy(b, a)
        print(f"ZIP({a}, {b}) = {ab:.4f}")
        print(f"ZIP({b}, {a}) = {ba:.4f}")
        assert abs(ab - ba) < 1e-6, "Symmetry check failed!"
        print("Symmetry check passed.")