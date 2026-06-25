from __future__ import annotations

import numpy as np


def minkowski_distance(x: np.ndarray, y: np.ndarray, p: float = 2) -> float:
    """Minkowski distance of order *p* between two vectors."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return float(np.sum(np.abs(x - y) ** p) ** (1.0 / p))


def euclidean_distance(x: np.ndarray, y: np.ndarray) -> float:
    """Euclidean (L2) distance between two vectors."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return float(np.sqrt(np.sum((x - y) ** 2)))


def euclidean_distance_squared(x: np.ndarray, y: np.ndarray) -> float:
    """Squared Euclidean distance — used by the Gaussian RBF kernel."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return float(np.sum((x - y) ** 2))
