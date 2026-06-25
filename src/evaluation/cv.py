from __future__ import annotations

from typing import Dict, List

import numpy as np

from ..knn.classifier import knn_classify
from ..knn.regressor import knn_regress
from ..knn.enn import edited_nn
from ..distance import minkowski_distance
from .metrics import classification_error, mean_squared_error


def evaluate_5x2(
    dataset_key: str,
    encoded_datasets: Dict,
    cv_splits: Dict,
    tuned_params: Dict,
    use_enn: bool = False,
) -> List[float]:
    """5×2 cross-validation evaluation with optional ENN reduction.

    Each of the 5 repetitions produces 2 scores (train/test swapped),
    giving 10 scores total.

    Returns
    -------
    List of 10 performance scores.
    Classification → accuracy.  Regression → MSE.
    """
    data = encoded_datasets[dataset_key]
    X = data["X"].values
    y = data["y"].values
    task = data["meta"]["task"]

    params = tuned_params[dataset_key]
    splits = cv_splits[dataset_key]["splits"]
    tune_set = set(cv_splits[dataset_key]["tune_idx"].tolist())

    scores: List[float] = []

    for fold_idx, (idx_a, idx_b) in enumerate(splits):
        for train_idx, test_idx in [(idx_a, idx_b), (idx_b, idx_a)]:
            # Strip tuning indices to prevent data leakage
            train_idx = [i for i in train_idx if i not in tune_set]
            test_idx  = [i for i in test_idx  if i not in tune_set]

            X_train, y_train = X[train_idx], y[train_idx]
            X_test,  y_test  = X[test_idx],  y[test_idx]

            if use_enn:
                X_train, y_train = edited_nn(
                    X_train, y_train,
                    X_test[:50], y_test[:50],
                    task=task,
                    epsilon=params.get("epsilon"),
                )

            preds = []
            if task == "classification":
                for x in X_test:
                    preds.append(
                        knn_classify(x, X_train, y_train,
                                     k=params["k"],
                                     distance_fn=minkowski_distance,
                                     p=params["p"])
                    )
                score = 1.0 - classification_error(y_test, preds)  # accuracy
            else:
                for x in X_test:
                    pval, _ = knn_regress(x, X_train, y_train,
                                          k=params["k"], gamma=params["gamma"])
                    preds.append(pval)
                score = mean_squared_error(y_test, preds)

            scores.append(score)

        print(f"  {dataset_key} fold {fold_idx + 1}/5 complete")

    return scores
