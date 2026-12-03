"""Tests for the probing module (probes and protocols)."""

import numpy as np
import pytest

from src.probing import (
    KMeansProbe,
    KNNProbe,
    LinearProbe,
    MLPProbe,
    few_label,
    two_fold,
    within_groups,
)


def _clusters(n_per_class=20, d=16, n_classes=6, noise=0.05, seed=0):
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(n_classes), n_per_class)
    Z = np.eye(d)[:n_classes][y] + noise * rng.normal(size=(len(y), d))
    return Z / np.linalg.norm(Z, axis=1, keepdims=True), y


@pytest.mark.parametrize(
    'probe', [KNNProbe(3), LinearProbe(), MLPProbe(epochs=30)]
)
def test_supervised_probes_fit_predict_score(probe):
    """Supervised probes separate clean clusters and keep the label values."""
    Z, y = _clusters()
    y = y + 3  # labels need not start at 0
    assert probe.supervised
    assert probe.fit(Z[::2], y[::2]).score(Z[1::2], y[1::2]) > 0.95
    assert set(probe.predict(Z)) <= set(y)


def test_mlp_probe_is_seeded():
    """Same seed, same predictions."""
    Z, y = _clusters()
    a = MLPProbe(epochs=5, seed=1).fit(Z, y).predict(Z)
    b = MLPProbe(epochs=5, seed=1).fit(Z, y).predict(Z)
    assert np.array_equal(a, b)


def test_kmeans_probe_is_unsupervised():
    """Fit ignores labels; NMI and purity are near 1 on clean clusters."""
    Z, y = _clusters()
    km = KMeansProbe(6)
    assert not km.supervised
    km.fit(Z)
    assert km.score(Z, y) > 0.95
    assert km.purity(Z, y) > 0.95


def test_protocols_take_any_probe():
    """two_fold / within_groups / few_label accept linear and MLP probes."""
    Z, y = _clusters(n_per_class=30)
    fac = {'lin': LinearProbe, 'mlp': lambda: MLPProbe(epochs=20)}
    assert all(v > 0.9 for v in two_fold(fac, Z, y).values())
    assert all(v > 0.9 for v in within_groups(fac, Z, y, y % 2).values())
    out = few_label(fac, Z, y, ns=[5], repeats=1)
    assert set(out) == {(5, 'lin'), (5, 'mlp')}


def test_probe_accuracies_scopes_and_keys():
    """Private and comm accuracies per scope; identity maps keep clean clusters at ~1."""
    from src.probing import probe_accuracies, scope_masks

    Z, y = _clusters(n_per_class=30)
    classes = {0: {0, 1, 2, 3}, 1: {2, 3, 4, 5}}
    own = {0: Z, 1: Z}
    mapped = {(0, 1): Z, (1, 0): Z}
    out = probe_accuracies(own, mapped, y, classes)
    assert set(out) == {
        f'{p}_{k}_{s}'
        for p in ('knn', 'linear')
        for k, scopes in (
            ('private', ('all', 'seen', 'unseen')),
            ('comm', ('all', 'both', 'tx_only', 'rx_only')),
        )
        for s in scopes
    }
    assert all(v > 0.95 for v in out.values())
    m = scope_masks(y, rx=classes[1], tx=classes[0])
    assert set(y[m['both']]) == {2, 3}
    assert set(y[m['tx_only']]) == {0, 1}
    assert set(y[m['rx_only']]) == {4, 5}
