# Financial Forecasting Augmentation

Code, data, and results for:

**Hybrid Quantitative ML Model: A Two-Phase Empirical Diagnosis of Data Leakage and Metric Misuse**
Vivian Chan, Mohammad Husain, Antoine Si
IEEE BigData 2026, Undergraduate and REU Consortium (paper SP17221)

Published LSTM stock-forecasting studies often report price-level R² above 0.99 and directional accuracy (DA) above 95%. This project reproduces that kind of result (Phase 1, random split), then re-evaluates the same pipeline with a chronological split (Phase 2) to see what survives. It also tests whether three data-augmentation methods (CycleGAN, WGAN-GP, SMOTE-TS) and a quantum-enhanced LSTM (QLSTM) improve forecasting once the evaluation is valid.

**Main finding:** under a valid evaluation, no augmentation method significantly improves DA in any asset, and DA is within sampling error of chance. Phase 1 numbers are inflated by autocorrelation, by how successive test points are scored, and by other evaluation choices.

---

## Key definitions

- **Autocorrelation Inflation Effect (AIE):** apparent price-level accuracy produced by autocorrelation surviving the train/test partition, rather than by predictive skill. A zero-parameter persistence model (tomorrow = today) already reaches R² of 0.96 to 0.98 on these series.
- **Leakage Inflation Ratio (LIR):** Phase 1 DA divided by Phase 2 DA, per model, using AAPL. It captures the combined effect of the random split and how Phase 1 was scored, not leakage alone.

```
LIR = Phase 1 DA / Phase 2 DA
```

| | LSTM | WGAN | SMOTE | CycleGAN | QLSTM |
|---|---|---|---|---|---|
| Phase 1 DA | 94.6% | 90.7% | 93.2% | 98.3% | 51.8% |
| Phase 2 DA (AAPL) | 50.90% | 51.36% | 51.41% | 50.96% | 50.96% |
| LIR | 1.86x | 1.77x | 1.81x | 1.93x | 1.02x |

Mean LIR across the five models is 1.68x (1.84x excluding QLSTM, whose Phase 1 accuracy was not inflated).

---

## Results (Phase 2, chronological split 65/15/20, 10 trials)

**Persistence baseline R² (price level), 2020 to 2023**

| asset | persistence R² |
|---|---|
| AAPL | 0.9600 |
| MSFT | 0.9706 |
| GOOGL | 0.9631 |
| BTC-USD | 0.9838 |

**Baseline LSTM directional accuracy:** AAPL 50.90%, MSFT 49.66%, GOOGL 52.20%, BTC-USD 47.42%. With 177 test comparisons per equity, a single-trial 95% interval is about ±7.4 pp.

**Augmentation:** no method significantly improves DA in any asset. Four degradations reach nominal significance (WGAN-GP on GOOGL and MSFT; CycleGAN and SMOTE-TS on BTC-USD), and none survives Bonferroni correction across 12 comparisons (alpha = 0.05/12). Per-method values, paired t-test, Wilcoxon, and McNemar p-values are in `results/day9_augmentation.json`.

**Quantum ablation (AAPL, hidden size 32, 5 trials):** classical LSTM DA 52.20% ± 0.58, QLSTM 50.96% ± 0.66 (classical ahead by 1.24 pp). Neither information coefficient is distinguishable from zero. The Phase 1 QLSTM R² of -27.74 does not reappear under the valid evaluation.

**Separating the leakage mechanisms (baseline LSTM, mean of 4 assets, 10 trials):**

| split | checkpoint chosen on | DA all pairs | DA adjacent pairs | R² |
|---|---|---|---|---|
| chronological | validation | 48.83 | 48.83 | 0.91 |
| chronological | test | 48.42 | 48.42 | 0.95 |
| random | validation | 71.04 | 50.75 | 0.99 |
| random | test | 71.32 | 50.74 | 0.99 |

Choosing the checkpoint on the test set produced no detectable inflation here. Random splitting inflates DA mainly because successive test points are often not adjacent days. Restricted to consecutive trading days, random-split DA is about 50.7%. Neither random-split setting reproduces the Phase 1 value of 94.6%, so this decomposition explains part of the Phase 1 inflation, not all of it.

**Holdout 2024 to 2025** (trained on 2020 to 2023): DA 50.44% (AAPL), 49.65% (MSFT), 50.40% (GOOGL), 48.35% (BTC-USD), within sampling error of chance. A Diebold-Mariano test on price-level squared error favors the persistence baseline for every asset.

**Robustness:** DA stayed between 45.6% and 52.9% across nine configurations (training fraction 60 to 70%, sequence length 10 to 30 days).

**Regime analysis:** 8 valid asset-regime pairs (the COVID crash window is too short). Spearman correlation between realized volatility and augmentation benefit: rho = 0.3095, p = 0.4556. Inconclusive and underpowered, not a rejection.

---

## What each file reproduces

| paper content | file |
|---|---|
| Phase 1 reported metrics (Table I) | `notebooks/day1_baseline.py` (`PART1` dictionary) |
| Persistence R², quantum ablation, 10-seed augmentation, Sharpe vs. cost | `notebooks/day9_rerun.py` -> `results/day9_*.json`, `results/day9_persistence.csv` |
| Reproduction check, leakage 2x2, holdout, Diebold-Mariano, robustness grid | `notebooks/day10_final_checks.ipynb` -> `results/final_checks/*.csv` |
| Regime analysis | `notebooks/day5_regime_analysis.py` |
| Earlier development steps | `day2` to `day4`, `day6`, `day7` in `notebooks/` |

Important caveat on Phase 1: the Phase 1 numbers in `day1_baseline.py` are recorded as originally reported. There is no script in this repo that regenerates them. The leakage experiment above (`day10_final_checks.ipynb`) re-creates random-split conditions but does not reproduce 94.6%.

`figures.py` is leftover from an earlier draft. The published paper's only figure (Fig. 1) is drawn in LaTeX/TikZ, so `figures.py` is not needed to reproduce it.

---

## Repository layout

```
├── notebooks/
│   ├── day1_baseline.py ... day7_review01.py   # development steps (Kaggle notebooks)
│   ├── day9_rerun.py                           # final reproducibility run for the paper
│   └── day10_final_checks.ipynb                # leakage, holdout, DM, robustness
├── utils/                  # features.py, metrics.py, training.py
├── data/
│   ├── raw/                # pinned prices used in the paper (2020-2023)
│   └── raw_2020_2025/      # prices including the 2024-2025 holdout
├── results/                # JSON/CSV outputs; final_checks/ from day10
├── figures.py
└── requirements.txt
```

---

## Setup

```
git clone https://github.com/vnnviv/financial-forecasting-augmentation
cd financial-forecasting-augmentation
pip install -r requirements.txt
python notebooks/day9_rerun.py
```

Run on a GPU (the paper used Kaggle, NVIDIA T4). The quantum runs simulate circuits with PennyLane and are the slowest part. Seeds are `42 + 13*i` for trial `i`.

**Data notes**
- `data/raw/*.csv` are the pinned prices used in the paper. yfinance re-adjusts history over time, so fresh downloads can differ slightly from the pinned files. Use the pinned files to match the paper.
- The pinned CSVs contain a stray second row (a ticker label such as `,AAPL`) under the header. Load them with `pd.to_numeric(..., errors="coerce")` and drop non-numeric rows, as the notebooks do.

---

## Limitations

Four large-cap tickers, daily closes, 2020 to 2023 (plus a 2024 to 2025 holdout), and a single model family. The test window gives about 177 directional comparisons per equity, so differences smaller than about 7 pp cannot be resolved in a single trial. The quantum models are simulated, not run on hardware. No claim is made about live-trading performance.

## Citation

V. Chan, M. Husain, and A. Si, "Hybrid Quantitative ML Model: A Two-Phase Empirical Diagnosis of Data Leakage and Metric Misuse," IEEE BigData 2026, Undergraduate and REU Consortium.
