from __future__ import annotations

from typing import Dict, List

import pandas as pd


def fit_onehot_encoders(
    X_train: pd.DataFrame,
    categorical_cols: List[int],
) -> Dict:
    """Learn category levels from training data for one-hot encoding."""
    encoders: Dict = {}
    for col in categorical_cols:
        encoders[col] = X_train[col].astype(str).unique().tolist()
    return encoders


def apply_onehot_encoding(X: pd.DataFrame, encoders: Dict) -> pd.DataFrame:
    """One-hot encode categorical columns using precomputed category mappings.

    Original categorical columns are dropped after encoding.
    """
    X_enc = X.copy()
    for col, categories in encoders.items():
        for cat in categories:
            X_enc[f"{col}_{cat}"] = (X_enc[col].astype(str) == cat).astype(int)
        X_enc.drop(columns=[col], inplace=True)
    return X_enc
