"""Uncertainty for the fixed test split: bootstrap CIs and McNemar tests.

Both routines operate on saved binary predictions only, so they can be recomputed
from artifacts/predictions.csv without reloading any model.
"""
import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import f1_score


def _cells(y, pred):
    """Confusion cells (tp, fn, fp, tn) as a probability vector."""
    y = np.asarray(y).astype(int)
    pred = np.asarray(pred).astype(int)
    counts = np.array([np.sum((y == 1) & (pred == 1)), np.sum((y == 1) & (pred == 0)),
                       np.sum((y == 0) & (pred == 1)), np.sum((y == 0) & (pred == 0))], dtype=float)
    return counts / counts.sum(), counts


def bootstrap_f1(y, pred, n_boot=2000, seed=0):
    """Percentile bootstrap CI for phishing F1 on a fixed test split.

    Resampling (label, prediction) pairs only depends on their joint counts, so a
    multinomial draw reproduces the non-stratified bootstrap exactly and is fast.
    """
    y = np.asarray(y)
    pred = np.asarray(pred)
    probability, counts = _cells(y, pred)
    draws = np.random.default_rng(seed).multinomial(len(y), probability, size=n_boot).astype(float)
    tp, fn, fp = draws[:, 0], draws[:, 1], draws[:, 2]
    denominator = 2 * tp + fp + fn
    with np.errstate(divide='ignore', invalid='ignore'):
        f1 = np.where(denominator > 0, 2 * tp / denominator, 0.0)
    return {
        'f1': float(f1_score(y, pred, zero_division=0)),
        'mean': float(f1.mean()),
        'lo': float(np.percentile(f1, 2.5)),
        'hi': float(np.percentile(f1, 97.5)),
        'n_boot': int(n_boot),
        'cells': [int(value) for value in counts],
    }


def mcnemar(y, pred_a, pred_b):
    """Exact McNemar test on the discordant pairs of two classifiers."""
    y = np.asarray(y)
    right_a = np.asarray(pred_a) == y
    right_b = np.asarray(pred_b) == y
    a_only = int(np.sum(right_a & ~right_b))
    b_only = int(np.sum(~right_a & right_b))
    trials = a_only + b_only
    p_value = 1.0 if trials == 0 else float(binomtest(min(a_only, b_only), trials, 0.5).pvalue)
    return {'a_only_correct': a_only, 'b_only_correct': b_only,
            'discordant': trials, 'p_value': p_value}
