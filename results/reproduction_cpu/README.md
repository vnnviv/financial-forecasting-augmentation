# Independent CPU re-run of `day10_final_checks.ipynb`

This folder holds a full re-run of the verification notebook (10 seeds, every section) on different hardware and software from the paper's runs:

- **Machine:** 2-core CPU, no GPU
- **Software:** Python 3.13, PyTorch 2.15 (CPU), NumPy 2.5, pandas 3.0, scikit-learn 1.9, SciPy 1.18
- **Data:** the pinned prices in `data/`, with no downloads
- **Runtime:** 50 minutes

The paper's own runs used a Kaggle T4 GPU, and their outputs are in `../final_checks/`. The numbers below are not expected to match the paper digit for digit, because GPU vs. CPU and the library versions change a few individual predictions. The question is whether every conclusion holds.

| check | paper | this re-run | holds? |
|---|---|---|---|
| Baseline DA, AAPL / MSFT / GOOGL / BTC-USD | 50.90 / 49.66 / 52.20 / 47.42 | 51.13 / 49.72 / 52.20 / 46.67 | yes, within about one seed std (0.5–1.1 pp) |
| Diebold–Mariano vs. persistence, median p | ≤ 0.005 for every asset | ≤ 0.0008 for every asset | yes |
| Leakage 2×2, all-pairs DA (chrono val / chrono test / random val / random test) | 48.83 / 48.42 / 71.04 / 71.32 | 48.88 / 48.42 / 71.01 / 71.04 | yes |
| Leakage 2×2, adjacent-pair DA under a random split | 50.75 / 50.74 | 50.45 / 50.24 | yes, chance level |
| Holdout 2024–2025 model DA | 50.44 / 49.65 / 50.40 / 48.35 | 50.58 / 49.90 / 50.37 / 48.13 | yes, all within ±4.47 pp of chance |
| Holdout persistence DA | 52.08 / 48.96 / 50.83 / 48.10 | 52.08 / 48.96 / 50.83 / 48.10 | exact (no training involved) |
| Robustness range across 9 configurations | 45.6–52.9 | 46.0–53.3 | yes |
