from __future__ import annotations

import os
from typing import Dict, Tuple

import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "..", "data")

# Central dataset registry
# task         : "classification" or "regression"
# target_col   : column index of the label (-1 = last column)
# categorical_cols : list of 0-based column indices that are categorical
# missing_values   : strings treated as NaN on read
DATASETS: Dict[str, dict] = {
    "breast_cancer": {
        "file": "breast-cancer-wisconsin.data",
        "task": "classification",
        "target_col": -1,
        "categorical_cols": [],
        "missing_values": ["?"],
    },
    "car_evaluation": {
        "file": "car.data",
        "task": "classification",
        "target_col": -1,
        "categorical_cols": [0, 1, 2, 3, 4, 5],
        "missing_values": [],
    },
    "abalone": {
        "file": "abalone.data",
        "task": "regression",
        "target_col": -1,
        "categorical_cols": [0],
        "missing_values": [],
    },
    "computer_hardware": {
        "file": "machine.data",
        "task": "regression",
        "target_col": -1,
        "categorical_cols": [0, 1],
        "missing_values": [],
    },
}


def load_dataset(
    dataset_key: str,
    data_dir: str = DATA_DIR,
) -> Tuple[pd.DataFrame, pd.Series, dict]:
    """Load a single dataset by registry key.

    Returns
    -------
    X      : feature DataFrame (all columns except target)
    y      : target Series
    config : metadata dict from DATASETS registry
    """
    config = DATASETS[dataset_key]
    file_path = os.path.join(data_dir, config["file"])

    if not os.path.exists(file_path):
        raise FileNotFoundError(
            f"Dataset file not found: {file_path}\n"
            "Run  python data/download_data.py  to fetch all datasets."
        )

    df = pd.read_csv(file_path, header=None, na_values=config["missing_values"])

    target_col = config["target_col"]
    y = df.iloc[:, target_col]
    X = df.drop(columns=[df.columns[target_col]])

    return X, y, config


def load_all_datasets(data_dir: str = DATA_DIR) -> Dict[str, dict]:
    """Load every dataset defined in the registry.

    Returns a dict keyed by dataset name with "X", "y", "meta" entries.
    """
    result = {}
    for key in DATASETS:
        X, y, meta = load_dataset(key, data_dir)
        result[key] = {"X": X, "y": y, "meta": meta}
    return result
