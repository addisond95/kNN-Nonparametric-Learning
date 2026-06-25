from __future__ import annotations

import numpy as np


def classification_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Misclassification rate (1 - accuracy)."""
    return 1.0 - float(np.mean(np.array(y_true) == np.array(y_pred)))


def mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean squared error."""
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    return float(np.mean((y_true - y_pred) ** 2))
