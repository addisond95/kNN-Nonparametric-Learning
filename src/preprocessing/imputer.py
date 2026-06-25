from __future__ import annotations

from typing import Dict, List

import pandas as pd


def fit_imputers(
    X_train: pd.DataFrame,
    categorical_cols: List[int],
) -> Dict:
    """Fit imputation values from *training* data only.

    Numeric columns → mean imputation.
    Categorical columns → most-frequent-value imputation.
    """
    imputers: Dict = {}
    for col in X_train.columns:
        if col in categorical_cols:
            mode = X_train[col].mode(dropna=True)
            imputers[col] = mode.iloc[0] if not mode.empty else None
        else:
            try:
                numeric = pd.to_numeric(X_train[col], errors="raise")
                imputers[col] = numeric.mean()
            except Exception:
                mode = X_train[col].mode(dropna=True)
                imputers[col] = mode.iloc[0] if not mode.empty else None
    return imputers


def apply_imputers(X: pd.DataFrame, imputers: Dict) -> pd.DataFrame:
    """Fill missing values using previously fitted imputers."""
    X_filled = X.copy()
    for col, value in imputers.items():
        X_filled[col] = X_filled[col].fillna(value)
    return X_filled
