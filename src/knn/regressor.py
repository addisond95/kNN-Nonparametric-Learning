from __future__ import annotations

from typing import List, Tuple

import numpy as np

from ..kernel import gaussian_rbf_kernel
from ..distance import euclidean_distance
from .neighbors import knn_neighbors


def knn_regress(
    x_query: np.ndarray,
    X_train: np.ndarray,
    y_train: np.ndarray,
    k: int,
    gamma: float,
) -> Tuple[float, List[dict]]:
    """Predict a continuous target via Gaussian kernel-weighted kNN regression.

    Falls back to the unweighted mean if all kernel weights round to zero.

    Returns
    -------
    y_pred       : predicted value
    neighbours   : list of dicts with index, distance, weight, and target
    """
    neighbours = knn_neighbors(x_query, X_train, k, distance_fn=euclidean_distance)

    weights, weighted_targets, info = [], [], []
    for idx, dist in neighbours:
        w = gaussian_rbf_kernel(dist ** 2, gamma)
        weights.append(w)
        weighted_targets.append(w * float(y_train[idx]))
        info.append({"index": idx, "distance": dist, "weight": w, "target": y_train[idx]})

    weight_sum = sum(weights)
    if weight_sum == 0:
        y_pred = float(np.mean([float(y_train[idx]) for idx, _ in neighbours]))
    else:
        y_pred = sum(weighted_targets) / weight_sum

    return y_pred, info
