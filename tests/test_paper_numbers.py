"""
Fast checks that the numbers in the paper match the pinned data and the stored
results. No training, no GPU; the whole file runs in a few seconds:

    pytest -q

What is recomputed from raw prices (independent of the stored results):
  - persistence R^2 on the 2020-2023 test segment (Table III)
  - persistence DA on the 2024-2025 holdout (Section VI-C)

What is checked against the stored result files:
  - baseline and augmented DA per asset, and the three p-values (Table III)
  - Bonferroni and Holm across the 12-comparison family
  - per-model LIR and its means (Table I)
  - quantum ablation summary (Table V)
  - leakage 2x2 averages (Table II), holdout DA, robustness range
"""

import json
import os
import sys

import numpy as np
import pandas as pd
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'notebooks'))

from utils.features import compute_features, temporal_split  # noqa: E402
from utils.metrics import persistence_baseline  # noqa: E402
import multiple_comparisons as mc  # noqa: E402

ASSETS = ['AAPL', 'MSFT', 'GOOGL', 'BTC-USD']
RESULTS = os.path.join(ROOT, 'results')


def load_pinned(ticker, folder='raw'):
    path = os.path.join(ROOT, 'data', folder, ticker.replace('-', '_') + '.csv')
    px = pd.read_csv(path)
    px['Close'] = pd.to_numeric(px['Close'], errors='coerce')
    return px.dropna(subset=['Close']).reset_index(drop=True)


def load_json(name):
    with open(os.path.join(RESULTS, name)) as f:
        return json.load(f)


# ── recomputed from raw prices ────────────────────────────────────────────────

PAPER_PERSIST_R2 = {'AAPL': 0.9600, 'MSFT': 0.9706, 'GOOGL': 0.9631, 'BTC-USD': 0.9838}


@pytest.mark.parametrize('ticker', ASSETS)
def test_persistence_r2_from_pinned_prices(ticker):
    feats = compute_features(load_pinned(ticker)[['Close']])
    _, _, test = temporal_split(feats)
    r2 = persistence_baseline(test['Close'].values)['R2_price']
    assert r2 == pytest.approx(PAPER_PERSIST_R2[ticker], abs=5e-4)


HOLDOUT_PERSIST_DA = {'AAPL': 52.08, 'MSFT': 48.96, 'GOOGL': 50.83, 'BTC-USD': 48.10}


@pytest.mark.parametrize('ticker', ASSETS)
def test_holdout_persistence_da_from_pinned_prices(ticker):
    # same construction as Section 2 of day10_final_checks.ipynb: features over
    # 2020-2025, test targets start at the 21st holdout row (sequence length 20)
    px = load_pinned(ticker, 'raw_2020_2025')
    px['Date'] = pd.to_datetime(px['Date'])
    feats = compute_features(px[['Date', 'Close']])
    n23 = int((feats['Date'] <= '2023-12-31').sum())
    yt = feats['Close'].values[n23 + 20:]
    persist = np.mean(np.sign(np.diff(yt[1:])) == np.sign(np.diff(yt[:-1]))) * 100
    assert persist == pytest.approx(HOLDOUT_PERSIST_DA[ticker], abs=0.01)


# ── stored results vs. paper ──────────────────────────────────────────────────

TABLE3_DA = {  # asset -> method -> DA %
    'AAPL':    {'baseline': 50.90, 'wgan_gp': 51.36, 'cyclegan': 50.96, 'smote_ts': 51.41},
    'MSFT':    {'baseline': 49.66, 'wgan_gp': 48.76, 'cyclegan': 49.27, 'smote_ts': 49.27},
    'GOOGL':   {'baseline': 52.20, 'wgan_gp': 50.39, 'cyclegan': 52.09, 'smote_ts': 52.37},
    'BTC-USD': {'baseline': 47.42, 'wgan_gp': 47.23, 'cyclegan': 46.40, 'smote_ts': 46.59},
}


@pytest.mark.parametrize('ticker', ASSETS)
def test_table3_directional_accuracy(ticker):
    aug = load_json('day9_augmentation.json')[ticker]['conditions']
    for method, paper in TABLE3_DA[ticker].items():
        assert aug[method]['DA']['mean'] * 100 == pytest.approx(paper, abs=0.01), method


def test_no_comparison_survives_correction():
    df, m, bonf = mc.multiple_comparisons(load_json('day9_augmentation.json'))
    assert m == 12
    assert bonf == pytest.approx(0.05 / 12)
    for test in ['ttest', 'wilcoxon', 'mcnemar']:
        assert not df[f'{test}_bonferroni'].any(), test
        assert not df[f'{test}_holm'].any(), test
    # four nominal degradations on the t-test, all negative
    nominal = df[df['ttest_nominal']]
    assert len(nominal) == 4
    assert (nominal['delta_pp'] < 0).all()
    # GOOGL WGAN-GP is the closest call
    assert df['ttest_p'].min() == pytest.approx(0.0045)


def test_lir():
    lr, mean_all, mean_excl = mc.lir(load_json('day9_augmentation.json'),
                                    load_json('day9_quantum.json'))
    expected = {'LSTM': 1.86, 'WGAN-GP': 1.77, 'SMOTE-TS': 1.81,
                'CycleGAN': 1.93, 'QLSTM': 1.02}
    for _, row in lr.iterrows():
        assert row['LIR'] == pytest.approx(expected[row['model']], abs=0.005)
    assert mean_all == pytest.approx(1.68, abs=0.005)
    assert mean_excl == pytest.approx(1.84, abs=0.005)


def test_quantum_ablation():
    q = load_json('day9_quantum.json')
    assert q['classical']['DA_all']['mean'] * 100 == pytest.approx(52.20, abs=0.01)
    assert q['qlstm']['DA_all']['mean'] * 100 == pytest.approx(50.96, abs=0.01)
    assert q['gap_pp_all'] == pytest.approx(1.24, abs=0.01)


def test_leakage_two_by_two():
    leak = pd.read_csv(os.path.join(RESULTS, 'final_checks', 'section1_leakage_runs.csv'))
    g = leak.groupby(['split', 'selection'])[['DA_all_pairs', 'DA_adjacent']].mean()
    assert g.loc[('chrono', 'val'), 'DA_all_pairs'] == pytest.approx(48.83, abs=0.01)
    assert g.loc[('chrono', 'test'), 'DA_all_pairs'] == pytest.approx(48.42, abs=0.01)
    assert g.loc[('random', 'val'), 'DA_all_pairs'] == pytest.approx(71.04, abs=0.01)
    assert g.loc[('random', 'test'), 'DA_all_pairs'] == pytest.approx(71.32, abs=0.01)
    assert g.loc[('random', 'val'), 'DA_adjacent'] == pytest.approx(50.75, abs=0.01)


def test_holdout_model_da():
    hold = pd.read_csv(os.path.join(RESULTS, 'final_checks', 'section2_holdout.csv'))
    paper = {'AAPL': 50.44, 'MSFT': 49.65, 'GOOGL': 50.40, 'BTC-USD': 48.35}
    for _, row in hold.iterrows():
        assert row['DA_mean'] == pytest.approx(paper[row['asset']], abs=0.01)
        assert row['persist_DA'] == pytest.approx(HOLDOUT_PERSIST_DA[row['asset']], abs=0.01)


def test_robustness_range():
    rob = pd.read_csv(os.path.join(RESULTS, 'final_checks', 'section3_robustness_runs.csv'))
    cfg = rob.groupby(['asset', 'train_frac', 'seq'])['DA'].mean()
    assert cfg.min() == pytest.approx(45.6, abs=0.05)
    assert cfg.max() == pytest.approx(52.9, abs=0.05)
