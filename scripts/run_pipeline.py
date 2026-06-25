"""
scripts/run_pipeline.py
=======================
End-to-end kNN pipeline:

  Data download → preprocessing → hyperparameter tuning → 5×2 CV → results

Run from the repository root:
    python scripts/run_pipeline.py

Data is downloaded automatically on first run if not already present.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

# ── Data download ──────────────────────────────────────────────────────────────
from data.download_data import download_all
download_all()

# ── Pipeline imports ───────────────────────────────────────────────────────────
from src.datasets.loader import load_all_datasets
from src.preprocessing.splits import create_5x2_splits
from src.preprocessing.imputer import fit_imputers, apply_imputers
from src.preprocessing.normalizer import fit_zscore, apply_zscore
from src.preprocessing.encoder import fit_onehot_encoders, apply_onehot_encoding
from src.evaluation.tuning import tune_hyperparameters
from src.evaluation.cv import evaluate_5x2
from src.visualization import build_summary_table, plot_cv_results, plot_mean_performance

RANDOM_SEED = 42


def section(title: str) -> None:
    print(f"\n{'=' * 60}\n  {title}\n{'=' * 60}")


def main() -> None:
    # ── 1. Load datasets ───────────────────────────────────────────────
    section("1. Loading datasets")
    loaded = load_all_datasets()
    for key, d in loaded.items():
        print(f"  {key}: X={d['X'].shape}, y={d['y'].shape}")

    # ── 2. Cross-validation splits ────────────────────────────────────
    section("2. Creating 5×2 CV splits (20 % tuning hold-out)")
    cv_splits = {}
    for key, d in loaded.items():
        y = d["y"].values
        task = d["meta"]["task"]
        cv_splits[key] = create_5x2_splits(d["X"].values, y, task, seed=RANDOM_SEED)
        info = cv_splits[key]
        print(f"  {key}: tuning={len(info['tune_idx'])}  "
              f"fold sizes={len(info['splits'][0][0])}/{len(info['splits'][0][1])}")

    # ── 3. Preprocessing ──────────────────────────────────────────────
    section("3. Preprocessing (impute → z-score → one-hot encode)")
    encoded = {}
    for key, d in loaded.items():
        X, y, meta = d["X"], d["y"], d["meta"]
        cat_cols   = meta["categorical_cols"]
        tune_idx   = cv_splits[key]["tune_idx"]

        # Fit all transformers on training data only
        X_train = X.drop(index=tune_idx)
        imputers         = fit_imputers(X_train, cat_cols)
        X_imp            = apply_imputers(X, imputers)

        X_train_imp      = apply_imputers(X_train, imputers)
        means, stds      = fit_zscore(X_train_imp, cat_cols)
        X_norm           = apply_zscore(X_imp, means, stds)

        X_train_norm     = apply_zscore(X_train_imp, means, stds)
        encoders         = fit_onehot_encoders(X_train_norm, cat_cols)
        X_enc            = apply_onehot_encoding(X_norm, encoders)

        encoded[key]     = {"X": X_enc, "y": y, "meta": meta}
        missing_left     = X_enc.isna().sum().sum()
        print(f"  {key}: {X_enc.shape[1]} features, {missing_left} missing values remaining")

    # ── 4. Hyperparameter tuning ──────────────────────────────────────
    section("4. Hyperparameter tuning on hold-out tuning set")
    print("  (this may take several minutes)")
    tuned_params = {}
    for key in encoded:
        tuned_params[key] = tune_hyperparameters(key, encoded, cv_splits)

    # ── 5. 5×2 CV evaluation ──────────────────────────────────────────
    section("5. Final 5×2 cross-validation evaluation")
    print("  (this is the most time-intensive step)")
    final_results = {}
    for key in encoded:
        final_results[key] = evaluate_5x2(key, encoded, cv_splits, tuned_params)

    # ── 6. Aggregation ────────────────────────────────────────────────
    section("6. Results")
    aggregated = {}
    for key, scores in final_results.items():
        s = np.array(scores, dtype=float)
        aggregated[key] = {
            "mean": s.mean(), "std": s.std(ddof=0),
            "variance": s.var(ddof=0), "all_scores": s,
        }

    summary = build_summary_table(aggregated, encoded)
    print(summary.to_string(index=False))

    # ── 7. Plots ──────────────────────────────────────────────────────
    section("7. Visualisations")
    plot_cv_results(aggregated, title="5×2 Cross-Validation Results (All Datasets)")
    plot_mean_performance(aggregated, encoded, title="Mean Performance — All Datasets")
    plot_cv_results(aggregated, exclude=["computer_hardware"],
                    title="5×2 CV Results (Excluding Computer Hardware)")
    plot_mean_performance(aggregated, encoded, exclude=["computer_hardware"],
                          title="Mean Performance (Excluding Computer Hardware)")

    print("\nPipeline complete.")


if __name__ == "__main__":
    main()
