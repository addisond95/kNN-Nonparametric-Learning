from __future__ import annotations

import random
from collections import Counter
from typing import Any, Callable, List

import numpy as np

from .neighbors import knn_neighbors


def knn_classify(
    x_query: np.ndarray,
    X_train: np.ndarray,
    y_train: np.ndarray,
    k: int,
    distance_fn: Callable,
    **distance_kwargs,
) -> Any:
    """Predict a class label via majority vote over the *k* nearest neighbours.

    Ties are broken by random selection.
    """
    neighbours = knn_neighbors(x_query, X_train, k, distance_fn, **distance_kwargs)
    labels = [y_train[idx] for idx, _ in neighbours]
    counts = Counter(labels)
    max_count = max(counts.values())
    candidates = [cls for cls, cnt in counts.items() if cnt == max_count]
    return random.choice(candidates)
