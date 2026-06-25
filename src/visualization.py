from __future__ import annotations

from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def build_summary_table(
    aggregated_results: Dict,
    encoded_datasets: Dict,
) -> pd.DataFrame:
    """Assemble a DataFrame of mean/std/variance per dataset."""
    rows = []
    for key, stats in aggregated_results.items():
        task = encoded_datasets[key]["meta"]["task"]
        metric = "Accuracy" if task == "classification" else "MSE"
        rows.append({
            "Dataset": key,
            "Task": task,
            "Metric": metric,
            "Mean": round(stats["mean"], 4),
            "Std Dev": round(stats["std"], 4),
            "Variance": round(stats["variance"], 4),
        })
    return pd.DataFrame(rows)


def plot_cv_results(
    aggregated_results: Dict,
    exclude: Optional[List[str]] = None,
    title: str = "5×2 Cross-Validation Results",
) -> None:
    """Line plot of all 10 CV scores per dataset."""
    exclude = exclude or []
    plt.figure(figsize=(10, 6))
    for key, stats in aggregated_results.items():
        if key in exclude:
            continue
        plt.plot(stats["all_scores"], marker="o", label=key)
    plt.xlabel("Run (1–10)")
    plt.ylabel("Accuracy / MSE")
    plt.title(title)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()


def plot_mean_performance(
    aggregated_results: Dict,
    encoded_datasets: Dict,
    exclude: Optional[List[str]] = None,
    title: str = "Mean Performance Across 5×2 CV",
) -> None:
    """Bar chart of mean CV performance per dataset."""
    exclude = exclude or []
    keys = [k for k in aggregated_results if k not in exclude]
    means = [aggregated_results[k]["mean"] for k in keys]

    plt.figure(figsize=(8, 5))
    bars = plt.bar(keys, means)
    for bar, val in zip(bars, means):
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.005,
            f"{val:.4f}",
            ha="center", va="bottom", fontsize=9,
        )
    plt.ylabel("Mean Accuracy / Mean MSE")
    plt.title(title)
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.show()
