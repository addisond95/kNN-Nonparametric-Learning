# kNN Nonparametric Learning

A clean, modular Python implementation of **k-Nearest Neighbours from scratch**, applied to four UCI benchmark datasets across both classification and regression tasks.

Originally developed as a university lab project ("Lab 1: Nonparametric Learning with k-Nearest Neighbors"). This repository restructures the original monolithic Jupyter notebook into a proper, testable Python package.

---

## What This Project Does

| Step | What Happens |
|---|---|
| Data loading | Four UCI datasets loaded from local CSV files |
| Preprocessing | Missing-value imputation → z-score normalisation → one-hot encoding (all fitted on training data only to prevent leakage) |
| Evaluation setup | 5×2 cross-validation with a 20 % held-out tuning set |
| kNN – classification | Majority vote over *k* nearest neighbours (Minkowski distance) |
| kNN – regression | Gaussian RBF kernel-weighted average over *k* nearest neighbours |
| ENN reduction | Edited Nearest Neighbour dataset reduction (optional) |
| Hyperparameter tuning | Grid search over *k*, Minkowski *p*, RBF *gamma*, regression *epsilon* |
| Evaluation | Accuracy (classification) and MSE (regression) across all 10 CV folds |
| Visualisation | Line plots and bar charts of per-fold and mean performance |

---

## Datasets

| Dataset | Task | Size | Source |
|---|---|---|---|
| Breast Cancer Wisconsin | Classification | 699 × 10 | UCI ML Repository |
| Car Evaluation | Classification | 1728 × 6 | UCI ML Repository |
| Abalone | Regression | 4177 × 8 | UCI ML Repository |
| Computer Hardware | Regression | 209 × 9 | UCI ML Repository |

All datasets are downloaded automatically on first run. They are **not** committed to the repository (excluded by `.gitignore`).

---

## Project Structure

```
kNN-Nonparametric-Learning/
├── data/
│   └── download_data.py       # auto-downloads all 4 UCI datasets
├── scripts/
│   └── run_pipeline.py        # end-to-end runner
├── src/
│   ├── datasets/
│   │   └── loader.py          # dataset registry + load_all_datasets()
│   ├── preprocessing/
│   │   ├── splits.py          # stratified 5×2 CV splitting
│   │   ├── imputer.py         # mean / mode imputation
│   │   ├── normalizer.py      # z-score normalisation
│   │   └── encoder.py         # one-hot encoding
│   ├── knn/
│   │   ├── neighbors.py       # k-nearest neighbour search
│   │   ├── classifier.py      # majority-vote kNN classification
│   │   ├── regressor.py       # Gaussian kernel-weighted kNN regression
│   │   └── enn.py             # Edited Nearest Neighbour reduction
│   ├── models/
│   │   └── null_models.py     # majority-class / mean baselines
│   ├── evaluation/
│   │   ├── metrics.py         # classification_error, mean_squared_error
│   │   ├── tuning.py          # grid-search hyperparameter tuning
│   │   └── cv.py              # 5×2 cross-validation evaluation
│   ├── distance.py            # Minkowski, Euclidean, squared-Euclidean
│   ├── kernel.py              # Gaussian RBF kernel
│   └── visualization.py      # summary table + CV plots
├── kNN_Nonparametric_Learning_LEGACY.ipynb
├── requirements.txt
└── README.md
```

---

## Quick Start

### 1 — Clone and create a virtual environment

```bash
git clone <your-repo-url>
cd kNN-Nonparametric-Learning
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2 — Run the full pipeline

```bash
python scripts/run_pipeline.py
```

On first run this downloads the datasets, then executes the full pipeline:
preprocessing → hyperparameter tuning → 5×2 CV → aggregated results → plots.

> **Note:** The full pipeline is computationally intensive (brute-force kNN).  
> Expect ~5–20 minutes depending on your hardware.

### 3 — Download data only (optional)

```bash
python data/download_data.py
```

---

## Key Design Decisions

- **No data leakage:** All preprocessing transformers (imputers, scaler, encoder) are fitted exclusively on training data and applied to all splits separately.
- **Pure Python / NumPy kNN:** No scikit-learn for the core algorithms — distance computation, neighbour search, prediction, and ENN are all implemented from scratch.
- **Reproducibility:** `RANDOM_SEED = 42` is used for all random operations (split generation, tie-breaking).
- **ENN is opt-in:** `evaluate_5x2(..., use_enn=True)` enables dataset reduction. It is off by default due to its O(n²) per-iteration cost.

---

## Requirements

```
numpy>=1.24
pandas>=2.0
matplotlib>=3.7
```

No scikit-learn, no PyTorch — only the three packages above.

---

## Legacy Notebook

The original notebook is preserved as `kNN_Nonparametric_Learning_LEGACY.ipynb` for reference.
