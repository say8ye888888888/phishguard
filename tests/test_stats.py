import numpy as np
from scipy.stats import binomtest
from sklearn.metrics import f1_score

from stats import bootstrap_f1, mcnemar


def _toy(n=500, seed=0):
    rng = np.random.default_rng(seed)
    labels = rng.integers(0, 2, n)
    predictions = np.where(rng.random(n) < 0.9, labels, 1 - labels)
    return labels, predictions


def test_bootstrap_point_estimate_matches_sklearn():
    labels, predictions = _toy()
    result = bootstrap_f1(labels, predictions, n_boot=200)
    assert abs(result['f1'] - f1_score(labels, predictions, zero_division=0)) < 1e-12
    assert result['lo'] < result['hi']
    assert result['n_boot'] == 200


def test_bootstrap_perfect_classifier_has_degenerate_interval():
    labels = np.array([0] * 100 + [1] * 100)
    result = bootstrap_f1(labels, labels, n_boot=50)
    assert result['f1'] == 1.0
    assert (result['lo'], result['hi']) == (1.0, 1.0)


def test_bootstrap_is_reproducible():
    labels, predictions = _toy()
    assert bootstrap_f1(labels, predictions) == bootstrap_f1(labels, predictions)


def test_mcnemar_counts_discordant_pairs():
    labels = np.zeros(12, dtype=int)
    better = np.zeros(12, dtype=int)
    worse = np.ones(12, dtype=int)
    test = mcnemar(labels, better, worse)
    assert test['a_only_correct'] == 12 and test['b_only_correct'] == 0
    assert test['discordant'] == 12
    assert test['p_value'] == binomtest(0, 12, 0.5).pvalue


def test_mcnemar_matches_exact_binomial():
    labels = np.zeros(12, dtype=int)
    a = np.zeros(12, dtype=int); a[:2] = 1
    b = np.zeros(12, dtype=int); b[2:] = 1
    test = mcnemar(labels, a, b)
    assert (test['a_only_correct'], test['b_only_correct']) == (10, 2)
    assert test['p_value'] == binomtest(2, 12, 0.5).pvalue


def test_mcnemar_identical_models():
    labels, predictions = _toy()
    test = mcnemar(labels, predictions, predictions)
    assert test['discordant'] == 0 and test['p_value'] == 1.0
