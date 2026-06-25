from __future__ import annotations

import random
from collections import Counter
from typing import Any

import numpy as np
import pandas as pd


def null_classification_predict(y_train: Any) -> Any:
    """Predict the most frequent class in *y_train* (random tie-break)."""
    counts = Counter(y_train)
    max_count = max(counts.values())
    candidates = [cls for cls, cnt in counts.items() if cnt == max_count]
    return random.choice(candidates)


def null_regression_predict(y_train: Any) -> float:
    """Predict the mean of *y_train*."""
    return float(pd.to_numeric(pd.Series(y_train), errors="coerce").mean())
