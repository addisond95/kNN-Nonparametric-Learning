from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np

RANDOM_SEED = 42


def stratified_split_indices(
    y: np.ndarray,
    test_size: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Stratified split for classification targets.

    Returns (split_indices, remaining_indices).
    """
    rng = np.random.default_rng(seed)
    indices = np.arange(len(y))
    split_indices: List[int] = []

    for cls in np.unique(y):
        cls_idx = indices[y == cls]
        rng.shuffle(cls_idx)
        n_test = int(len(cls_idx) * test_size)
        split_indices.extend(cls_idx[:n_test].tolist())

    split_arr = np.array(split_indices)
    remaining = np.setdiff1d(indices, split_arr)
    return split_arr, remaining


def create_5x2_splits(
    X: np.ndarray,
    y: np.ndarray,
    task: str,
    seed: int = RANDOM_SEED,
) -> Dict:
    """Create a 20 % tuning hold-out and 5 repetitions of 2-fold CV splits.

    Returns
    -------
    dict with keys:
        "tune_idx"  : indices of the held-out tuning set
        "splits"    : list of 5 (fold_a_idx, fold_b_idx) pairs from remaining data
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    indices = np.arange(n)

    if task == "classification":
        tune_idx, model_idx = stratified_split_indices(y, 0.2, seed)
    else:
        rng.shuffle(indices)
        n_tune = int(0.2 * n)
        tune_idx = indices[:n_tune]
        model_idx = indices[n_tune:]

    splits = []
    for i in range(5):
        rng_i = np.random.default_rng(seed + i)

        if task == "classification":
            fold1, fold2 = stratified_split_indices(y[model_idx], 0.5, seed + i)
            fold1 = model_idx[fold1]
            fold2 = model_idx[fold2]
        else:
            shuffled = model_idx.copy()
            rng_i.shuffle(shuffled)
            half = len(shuffled) // 2
            fold1 = shuffled[:half]
            fold2 = shuffled[half:]

        splits.append((fold1, fold2))

    return {"tune_idx": tune_idx, "splits": splits}
