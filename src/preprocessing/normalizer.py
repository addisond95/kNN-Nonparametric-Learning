from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


def fit_zscore(
    X_train: pd.DataFrame,
    categorical_cols: List[int],
) -> Tuple[Dict, Dict]:
    """Compute per-feature mean and std from training data.

    Categorical columns are skipped.  Zero-variance features default to std=1.
    """
    means: Dict = {}
    stds: Dict = {}

    for col in X_train.columns:
        if col in categorical_cols:
            continue
        col_values = pd.to_numeric(X_train[col], errors="coerce")
        mu = col_values.mean()
        sigma = col_values.std(ddof=0)
        if sigma == 0 or np.isnan(sigma):
            sigma = 1.0
        means[col] = mu
        stds[col] = sigma

    return means, stds


def apply_zscore(
    X: pd.DataFrame,
    means: Dict,
    stds: Dict,
) -> pd.DataFrame:
    """Apply z-score normalisation using precomputed statistics."""
    X_norm = X.copy()
    for col in means:
        X_norm[col] = (pd.to_numeric(X_norm[col], errors="coerce") - means[col]) / stds[col]
    return X_norm
