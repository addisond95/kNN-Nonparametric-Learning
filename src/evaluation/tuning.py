from __future__ import annotations

from typing import Dict

import numpy as np

from ..knn.classifier import knn_classify
from ..knn.regressor import knn_regress
from ..distance import minkowski_distance
from .metrics import classification_error, mean_squared_error


def tune_hyperparameters(
    dataset_key: str,
    encoded_datasets: Dict,
    cv_splits: Dict,
) -> Dict:
    """Select optimal kNN hyperparameters using the held-out tuning set.

    Classification grid: k ∈ {1,3,5,7},  p ∈ {1,2}
    Regression grid:     k ∈ {1,3,5,7},  gamma ∈ {0.1,0.5,1.0,2.0},
                         epsilon ∈ {0.5,1.0,2.0,5.0}

    Returns the best parameter dict.
    """
    data = encoded_datasets[dataset_key]
    X = data["X"].values
    y = data["y"].values
    task = data["meta"]["task"]

    tune_idx = cv_splits[dataset_key]["tune_idx"]
    train_mask = np.ones(len(X), dtype=bool)
    train_mask[tune_idx] = False

    X_train = X[train_mask]
    y_train = y[train_mask]
    X_tune = X[tune_idx]
    y_tune = y[tune_idx]

    best_score = None
    best_params: Dict = {}

    if task == "classification":
        for k in [1, 3, 5, 7]:
            for p in [1, 2]:
                preds = [
                    knn_classify(x, X_train, y_train, k=k,
                                 distance_fn=minkowski_distance, p=p)
                    for x in X_tune
                ]
                score = classification_error(y_tune, preds)
                if best_score is None or score < best_score:
                    best_score = score
                    best_params = {"k": k, "p": p}

    else:
        for k in [1, 3, 5, 7]:
            for gamma in [0.1, 0.5, 1.0, 2.0]:
                for epsilon in [0.5, 1.0, 2.0, 5.0]:
                    preds = [
                        knn_regress(x, X_train, y_train, k=k, gamma=gamma)[0]
                        for x in X_tune
                    ]
                    score = mean_squared_error(y_tune, preds)
                    if best_score is None or score < best_score:
                        best_score = score
                        best_params = {"k": k, "gamma": gamma, "epsilon": epsilon}

    print(f"  {dataset_key}: best score={best_score:.4f}  params={best_params}")
    return best_params
