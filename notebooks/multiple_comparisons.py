"""
Multiple-comparison correction and per-model LIR, recomputed from stored results.

Reads results/day9_augmentation.json (written by day9_rerun.py) and writes:

  results/multiple_comparisons.csv
      every method-asset comparison with its three p-values, Bonferroni and
      Holm decisions across the family of 12 (3 methods x 4 assets), per test
  results/lir.csv
      Leakage Inflation Ratio per model, each model divided by its OWN
      Phase 2 AAPL directional accuracy

No training, no GPU, runs in seconds:
    python notebooks/multiple_comparisons.py

Vivian Chan | 2026
"""

import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUG = os.path.join(ROOT, 'results', 'day9_augmentation.json')
QNT = os.path.join(ROOT, 'results', 'day9_quantum.json')
OUT_MC = os.path.join(ROOT, 'results', 'multiple_comparisons.csv')
OUT_LIR = os.path.join(ROOT, 'results', 'lir.csv')

ALPHA = 0.05
TESTS = ['ttest_p', 'wilcoxon_p', 'mcnemar_p']

# Phase 1 DA as originally reported (same values as PART1 in day1_baseline.py)
PHASE1_DA = {
    'LSTM': 0.946,
    'WGAN-GP': 0.907,
    'SMOTE-TS': 0.932,
    'CycleGAN': 0.983,
    'QLSTM': 0.518,
}


def holm(pvals, alpha=ALPHA):
    """Holm step-down. Returns a list of reject decisions in input order."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    reject = [False] * m
    for rank, i in enumerate(order):
        if pvals[i] <= alpha / (m - rank):
            reject[i] = True
        else:
            break  # once one fails, all larger p-values fail too
    return reject


def multiple_comparisons(aug):
    rows = []
    for asset, block in aug.items():
        for method, t in block['tests'].items():
            rows.append({'asset': asset, 'method': method,
                         'delta_pp': t['delta_pp'],
                         **{k: t[k] for k in TESTS}})
    df = pd.DataFrame(rows)
    m = len(df)
    bonf = ALPHA / m
    for k in TESTS:
        name = k.replace('_p', '')
        p = df[k].astype(float).tolist()
        df[f'{name}_nominal'] = [x < ALPHA for x in p]
        df[f'{name}_bonferroni'] = [x < bonf for x in p]
        df[f'{name}_holm'] = holm(p)
    return df, m, bonf


def lir(aug, qnt):
    aapl = aug['AAPL']['conditions']
    phase2 = {
        'LSTM': aapl['baseline']['DA']['mean'],
        'WGAN-GP': aapl['wgan_gp']['DA']['mean'],
        'SMOTE-TS': aapl['smote_ts']['DA']['mean'],
        'CycleGAN': aapl['cyclegan']['DA']['mean'],
        # QLSTM's Phase 2 DA comes from the capacity-matched ablation
        # (hidden size 32, 5 trials), not from the Phase 1 configuration.
        'QLSTM': qnt['qlstm']['DA_all']['mean'],
    }
    rows = [{'model': k, 'phase1_DA': PHASE1_DA[k], 'phase2_DA': phase2[k],
             'LIR': round(PHASE1_DA[k] / phase2[k], 4),
             'note': 'Phase 2 from hidden=32 ablation' if k == 'QLSTM' else ''}
            for k in PHASE1_DA]
    df = pd.DataFrame(rows)
    return df, df['LIR'].mean(), df.loc[df.model != 'QLSTM', 'LIR'].mean()


if __name__ == '__main__':
    with open(AUG) as f:
        aug = json.load(f)
    with open(QNT) as f:
        qnt = json.load(f)

    mc, m, bonf = multiple_comparisons(aug)
    mc.to_csv(OUT_MC, index=False)
    print(f"family size m = {m}, Bonferroni alpha = {ALPHA}/{m} = {bonf:.5f}")
    for k in TESTS:
        name = k.replace('_p', '')
        print(f"  {name:9s} nominal: {int(mc[f'{name}_nominal'].sum()):2d}   "
              f"Bonferroni: {int(mc[f'{name}_bonferroni'].sum())}   "
              f"Holm: {int(mc[f'{name}_holm'].sum())}   "
              f"smallest p = {mc[k].min():.4f}")
    print(f"saved: {OUT_MC}")

    lr, mean_all, mean_excl = lir(aug, qnt)
    lr.to_csv(OUT_LIR, index=False)
    print()
    print(lr.to_string(index=False))
    print(f"mean LIR = {mean_all:.2f}x  (excluding QLSTM: {mean_excl:.2f}x)")
    print(f"saved: {OUT_LIR}")
