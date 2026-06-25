from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from .classifier import knn_classify
from .regressor import knn_regress
from ..distance import minkowski_distance


def edited_nn(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_tune: np.ndarray,
    y_tune: np.ndarray,
    task: str,
    epsilon: Optional[float] = None,
    max_iters: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    """Edited Nearest Neighbour (ENN) dataset reduction.

    Iteratively removes training points that are misclassified (classification)
    or whose 1-NN leave-one-out prediction exceeds *epsilon* error (regression).
    Stops early if the tuning-set score degrades.

    Returns
    -------
    X_reduced, y_reduced : reduced training arrays
    """
    X_curr = X_train.copy()
    y_curr = y_train.copy()
    best_score: Optional[float] = None

    for it in range(max_iters):
        to_keep = []

        for i in range(len(X_curr)):
            X_loo = np.delete(X_curr, i, axis=0)
            y_loo = np.delete(y_curr, i, axis=0)
            x_q = X_curr[i]

            if task == "classification":
                pred = knn_classify(x_q, X_loo, y_loo, k=1,
                                    distance_fn=minkowski_distance, p=2)
                keep = pred == y_curr[i]
            else:
                pred, _ = knn_regress(x_q, X_loo, y_loo, k=1, gamma=1.0)
                keep = abs(pred - float(y_curr[i])) <= (epsilon or 1.0)

            if keep:
                to_keep.append(i)

        if len(to_keep) == len(X_curr):
            break  # no further reduction possible

        X_curr = X_curr[to_keep]
        y_curr = y_curr[to_keep]

        # Evaluate on tuning set to detect over-reduction
        preds = []
        if task == "classification":
            for x in X_tune:
                preds.append(knn_classify(x, X_curr, y_curr, k=1,
                                          distance_fn=minkowski_distance, p=2))
            score = float(np.mean(np.array(preds) == y_tune))
        else:
            for x in X_tune:
                p, _ = knn_regress(x, X_curr, y_curr, k=1, gamma=1.0)
                preds.append(p)
            score = float(np.mean((np.array(preds) - y_tune.astype(float)) ** 2))

        if best_score is not None:
            if task == "classification" and score < best_score:
                break
            if task == "regression" and score > best_score:
                break

        best_score = score
        print(f"  ENN iter {it + 1}: {len(X_curr)} points remaining")

    return X_curr, y_curr
