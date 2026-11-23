# Financial Forecasting Augmentation

[![paper-number checks](https://github.com/vnnviv/financial-forecasting-augmentation/actions/workflows/checks.yml/badge.svg)](https://github.com/vnnviv/financial-forecasting-augmentation/actions/workflows/checks.yml)

Code, data, and results for:

> **A Two-Phase Empirical Diagnosis of Data Leakage and Metric Misuse in Financial Time-Series Forecasting**
> Vivian Chan, Mohammad Husain, Antoine Si
> IEEE BigData 2026, Phoenix, AZ, Undergraduate and REU Consortium (paper SP17221)

Published LSTM stock-forecasting studies often report price-level R² above 0.99 and directional accuracy (DA) above 95%. This project reproduces that kind of result (Phase 1, random split), then re-evaluates the same pipeline with a chronological split (Phase 2) to see what survives. It also tests whether three data-augmentation methods (CycleGAN, WGAN-GP, SMOTE-TS) and a quantum-enhanced LSTM (QLSTM) improve forecasting once the evaluation is valid.

**Main finding:** under a valid evaluation, no augmentation method significantly improves DA in any asset, and DA is within sampling error of chance. Phase 1's numbers come from autocorrelation, from how successive test points were scored, and from other evaluation choices, not from forecasting skill.

---

## Check the paper's numbers in under a minute

No GPU and no training needed:

```
git clone https://github.com/vnnviv/financial-forecasting-augmentation
cd financial-forecasting-augmentation
pip install -r requirements.txt
pytest -q
```

`tests/test_paper_numbers.py` recomputes the persistence baselines directly from the pinned prices, and checks every number in Tables I–III and V and Sections V–VI against the stored result files. The same checks run on every push (badge above).

`python notebooks/multiple_comparisons.py` prints the Bonferroni and Holm decisions and the per-model LIR.

## Re-run the experiments

| what | how | time |
|---|---|---|
| Persistence, quantum ablation, 10-seed augmentation, Sharpe vs. cost | `python notebooks/day9_rerun.py` | ~3–5 h on a Kaggle T4 |
| Reproduction check, leakage 2×2, 2024–2025 holdout, Diebold–Mariano, robustness grid | `notebooks/day10_final_checks.ipynb` (set `QUICK = True` for a 5-minute dry run) | ~1–1.5 h on a T4 |

On Kaggle: create a notebook, turn on **GPU T4** and **Internet**, then run:

```
!git clone https://github.com/vnnviv/financial-forecasting-augmentation
%cd financial-forecasting-augmentation
!pip install -q pennylane
!python notebooks/day9_rerun.py
```

Both scripts train on the pinned prices in `data/` by default, so no download is needed. Seeds are `42 + 13*i` for trial `i`. `day9_rerun.py` has switches at the top (`RUN_EXP1_PERSISTENCE`, `RUN_EXP2_QUANTUM`, `RUN_EXP3_AUGMENT`) to run one experiment at a time. A partial run merges into `results/day9_all_results.json` instead of erasing it.

Expect small differences on other hardware. The paper's runs used a Kaggle T4 GPU. Re-running on a CPU with a newer PyTorch (2.x, Python 3.13):

- The persistence baselines and the QLSTM (seed 42: DA 51.98%, R² 0.6791, IC 0.0889) reproduce exactly.
- The GPU-trained classical LSTMs land one or two test-day predictions away for the same seed. Each prediction is worth about 0.56 pp of DA on a 177-day window.

The whole pipeline runs on a CPU, just slowly: about 12 minutes per seed for AAPL.

The full verification notebook was also re-run on a plain 2-core CPU (50 minutes). It is not expected to match digit for digit, and every conclusion held. For example:

- baseline DA 51.13 / 49.72 / 52.20 / 46.67 vs. the paper's 50.90 / 49.66 / 52.20 / 47.42
- random-split DA 71% on all pairs vs. 50% on adjacent pairs
- the holdout stays at chance

See [`results/reproduction_cpu/`](results/reproduction_cpu/).

---

## Key definitions

- **Autocorrelation Inflation Effect (AIE):** apparent price-level accuracy produced by autocorrelation surviving the train/test partition, rather than by predictive skill. A zero-parameter persistence model (tomorrow = today) already reaches R² of 0.960 to 0.984 on these series.
- **Leakage Inflation Ratio (LIR):** Phase 1 DA divided by Phase 2 DA, per model, using AAPL. Each model is divided by its own Phase 2 DA. It captures the combined effect of the random split and how Phase 1 was scored, not leakage alone.
- **Persistence directional accuracy:** a flat "tomorrow = today" forecast has no direction, so persistence DA carries the last observed move forward (it predicts that today's up/down move repeats tomorrow).

```
LIR = Phase 1 DA / Phase 2 DA
```

| | LSTM | WGAN-GP | SMOTE-TS | CycleGAN | QLSTM |
|---|---|---|---|---|---|
| Phase 1 DA | 94.6% | 90.7% | 93.2% | 98.3% | 51.8% |
| Phase 2 DA (AAPL) | 50.90% | 51.36% | 51.41% | 50.96% | 50.96%* |
| LIR | 1.86× | 1.77× | 1.81× | 1.93× | 1.02×* |

Mean LIR across the five models is 1.68× (1.84× excluding QLSTM, whose Phase 1 accuracy was not inflated).
\* QLSTM's Phase 2 DA comes from the capacity-matched ablation (hidden size 32, 5 trials), so its ratio compares two different training configurations.

---

## Results

**Evaluation protocol:** chronological split 65/15/20, 10 trials. This is a single fixed chronological holdout. Each model is trained once on the training segment, its checkpoint is selected on the validation segment, and it is scored once on the test segment. There is no walk-forward or rolling-origin retraining. The 2024–2025 holdout follows the same rule: models trained on 2020–2023 are applied without retraining.

### Persistence vs. baseline LSTM, 2020–2023 test segment

| asset | persistence R² (price) | baseline LSTM DA |
|---|---|---|
| AAPL | 0.9600 | 50.90% |
| MSFT | 0.9706 | 49.66% |
| GOOGL | 0.9631 | 52.20% |
| BTC-USD | 0.9838 | 47.42% |

With 177 test comparisons per equity, a single-trial 95% interval is about ±7.4 pp.

### Augmentation (Table III)

No method significantly improves DA in any asset. Four degradations reach nominal significance: WGAN-GP on GOOGL and MSFT, and CycleGAN and SMOTE-TS on BTC-USD. The correction family is 12 comparisons (3 methods × 4 assets), so the Bonferroni threshold is 0.05/12 ≈ 0.0042. None of the four survives it on any of the three tests, and Holm's step-down procedure gives the same result. The closest case is GOOGL WGAN-GP (paired t-test p = 0.0045), which is borderline.

- Per-method values and the paired t-test, Wilcoxon and McNemar p-values: `results/day9_augmentation.json`
- Bonferroni and Holm decisions per test: `results/multiple_comparisons.csv`

The `survives_bonferroni_4` field in the stored JSON comes from an earlier 4-comparison threshold (0.05/4). It is superseded by the CSV, and `day9_rerun.py` now writes 12-comparison fields.

### Quantum ablation (Table V)

AAPL, hidden size 32, 5 trials. Classical LSTM DA 52.20% ± 0.58, QLSTM 50.96% ± 0.66, so the classical model is ahead by 1.24 pp. Neither information coefficient is distinguishable from zero. The Phase 1 QLSTM R² of −27.74 does not reappear under the valid evaluation.

### Separating the leakage mechanisms (Table II)

Baseline LSTM, mean of 4 assets, 10 trials per cell:

| split | checkpoint chosen on | DA all pairs | DA adjacent pairs | R² |
|---|---|---|---|---|
| chronological | validation | 48.83 | 48.83 | 0.91 |
| chronological | test | 48.42 | 48.42 | 0.95 |
| random | validation | 71.04 | 50.75 | 0.99 |
| random | test | 71.32 | 50.74 | 0.99 |

Choosing the checkpoint on the test set produced no detectable inflation here. Random splitting inflates DA mainly because successive test points are often not adjacent days. Restricted to consecutive trading days, random-split DA is about 50.7%. Neither random-split setting reproduces the Phase 1 value of 94.6%, so this decomposition explains part of the Phase 1 inflation, not all of it.

### Out-of-sample holdout, 2024–2025

Trained on 2020–2023, with no retraining:

| asset | model DA | persistence DA |
|---|---|---|
| AAPL | 50.44% | 52.08% |
| MSFT | 49.65% | 48.96% |
| GOOGL | 50.40% | 50.83% |
| BTC-USD | 48.35% | 48.10% |

Every DA is within sampling error of chance (±4.47 pp at n = 481 per equity). A Diebold–Mariano test on price-level squared error favors the persistence baseline for every asset.

### Robustness and regimes

- **Robustness:** DA stayed between 45.6% and 52.9% across nine configurations (training fraction 60–70%, sequence length 10–30 days).
- **Regime analysis:** 8 valid asset-regime pairs, because the COVID-crash window is too short. The Spearman correlation between realized volatility and augmentation benefit is ρ = 0.3095 (p = 0.4556). This is inconclusive and underpowered, not a rejection.

---

## What each file reproduces

| paper content | file | output |
|---|---|---|
| Phase 1 reported metrics (Table I) | `notebooks/day1_baseline.py` (`PART1` dictionary) | recorded values, see caveat below |
| Persistence R², quantum ablation (Table V), 10-seed augmentation (Table III), Sharpe vs. cost (Table IV) | `notebooks/day9_rerun.py` | `results/day9_*.json`, `results/day9_persistence.csv` |
| Reproduction check, leakage 2×2 (Table II), holdout, Diebold–Mariano, robustness grid | `notebooks/day10_final_checks.ipynb` | `results/final_checks/*.csv` |
| Bonferroni / Holm across 12 comparisons, per-model LIR | `notebooks/multiple_comparisons.py` | `results/multiple_comparisons.csv`, `results/lir.csv` |
| Regime analysis (Section VII) | `notebooks/day5_regime_analysis.py` | printed |
| Fast consistency checks for all of the above | `tests/test_paper_numbers.py` | `pytest -q` |
| Earlier development steps | `day2`–`day4`, `day6`, `day7` in `notebooks/` | |

**Caveat on Phase 1:** the Phase 1 numbers in `day1_baseline.py` are recorded as originally reported, and no script in this repo regenerates them. The leakage experiment (`day10_final_checks.ipynb`) re-creates random-split conditions but does not reproduce 94.6%.

`archive/figures_early_draft.py` contains exploratory plots from an earlier draft that use some outdated numbers. The paper's only figure (Fig. 1) is drawn in LaTeX/TikZ.

---

## Repository layout

```
├── notebooks/
│   ├── day9_rerun.py                 # main reproducibility run for the paper
│   ├── day10_final_checks.ipynb      # leakage 2x2, holdout, Diebold-Mariano, robustness
│   ├── multiple_comparisons.py       # Bonferroni / Holm and LIR from stored results
│   └── day1 ... day7                 # development steps (Kaggle notebooks)
├── utils/                            # features, metrics, LSTM training loop
├── data/
│   ├── raw/                          # pinned prices used in the paper (2020-2023)
│   └── raw_2020_2025/                # pinned prices including the 2024-2025 holdout
├── results/                          # JSON/CSV outputs; final_checks/ from day10, reproduction_cpu/ re-run
├── tests/                            # pytest checks of every paper number
├── archive/                          # early-draft figure script, not used by the paper
├── CITATION.cff
├── LICENSE                           # MIT
└── requirements.txt
```

## Data notes

- `data/raw/*.csv` (2020–2023) and `data/raw_2020_2025/*.csv` are the pinned daily closes used in the paper, adjusted for splits and dividends, from yfinance. yfinance re-adjusts history over time, so fresh downloads can differ slightly. That is why the scripts use the pinned files by default and never overwrite them.
- The 2020–2023 CSVs contain a stray second row (a ticker label such as `,AAPL`) under the header. The scripts drop it with `pd.to_numeric(..., errors="coerce")`.

## Limitations

- **Narrow scope:** four large-cap tickers, daily closes, 2020–2023 plus a 2024–2025 holdout, and a single model family.
- **Resolution:** the test window gives about 177 directional comparisons per equity, so differences smaller than about 7 pp cannot be resolved in a single trial.
- **Seeds share a test window:** all ten seeds are scored on the same test window, so the seed-level paired t-test and Wilcoxon test measure variation from training and initialization, not from market sampling. McNemar's test, which pairs predictions over test days, is the more relevant test of whether an effect would hold in another period.
- **Simulated quantum models:** the QLSTM circuits are simulated with PennyLane, not run on quantum hardware.
- **No trading claim:** nothing here says anything about live-trading performance.

## Citation

V. Chan, M. Husain, and A. Si, "A Two-Phase Empirical Diagnosis of Data Leakage and Metric Misuse in Financial Time-Series Forecasting," in *Proc. IEEE Int. Conf. Big Data (BigData)*, Phoenix, AZ, USA, 2026.

```bibtex
@inproceedings{chan2026leakage,
  author    = {Chan, Vivian and Husain, Mohammad and Si, Antoine},
  title     = {A Two-Phase Empirical Diagnosis of Data Leakage and Metric Misuse
               in Financial Time-Series Forecasting},
  booktitle = {Proceedings of the IEEE International Conference on Big Data (BigData)},
  address   = {Phoenix, AZ, USA},
  year      = {2026}
}
```

To cite the code itself, use the **Cite this repository** button on GitHub, which reads `CITATION.cff`.

## License

Code is released under the [MIT License](LICENSE). Price data comes from Yahoo Finance via yfinance and is included for reproducibility only; it is subject to Yahoo's terms.
