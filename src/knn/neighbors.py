from __future__ import annotations

from typing import Callable, List, Tuple

import numpy as np


def knn_neighbors(
    x_query: np.ndarray,
    X_train: np.ndarray,
    k: int,
    distance_fn: Callable,
    **distance_kwargs,
) -> List[Tuple[int, float]]:
    """Find the *k* nearest neighbours of *x_query* in *X_train*.

    Returns a list of (index, distance) tuples sorted by ascending distance.
    """
    distances = [
        (idx, distance_fn(x_query, x_train, **distance_kwargs))
        for idx, x_train in enumerate(X_train)
    ]
    distances.sort(key=lambda t: t[1])
    return distances[:k]
