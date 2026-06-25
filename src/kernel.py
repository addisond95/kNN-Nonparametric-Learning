from __future__ import annotations

import math


def gaussian_rbf_kernel(dist_sq: float, gamma: float) -> float:
    """Gaussian RBF kernel weight from squared Euclidean distance.

    w = exp(-gamma * dist_sq)
    """
    return math.exp(-gamma * dist_sq)
