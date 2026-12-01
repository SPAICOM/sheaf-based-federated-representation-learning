"""Tests for the unseen-class probes (within-agent and cross-agent retrieval)."""

import numpy as np

from src.utils.unseen_probes import (
    instance_retrieval,
    label_retrieval,
    linear_acc,
    query_scopes,
    unit,
    within_probes,
)


def _clusters(n_per_class=20, d=16, n_classes=6, noise=0.05, seed=0):
    rng = np.random.default_rng(seed)
    y = np.repeat(np.arange(n_classes), n_per_class)
    Z = np.eye(d)[:n_classes][y] + noise * rng.normal(size=(len(y), d))
    return unit(Z), y


def test_query_scopes_partition_the_classes():
    """Shared / recv_unseen / send_unseen / both_unseen cover each class once."""
    y = np.arange(6)
    s = query_scopes(y, {0, 1, 2}, {1, 2, 3}, 6)
    assert set(np.flatnonzero(s['shared'])) == {1, 2}
    assert set(np.flatnonzero(s['recv_unseen'])) == {0}
    assert set(np.flatnonzero(s['send_unseen'])) == {3}
    assert set(np.flatnonzero(s['both_unseen'])) == {4, 5}
    assert 'both_unseen' not in query_scopes(y, {0}, {1}, 6, both_unseen=False)


def test_linear_acc_separable():
    """Well separated clusters are linearly separable."""
    Z, y = _clusters()
    assert linear_acc(Z[::2], y[::2], Z[1::2], y[1::2]) > 0.95


def test_within_probes_rows_and_ceiling():
    """All probes return their rows and are near 1 on clean clusters."""
    Z, y = _clusters()
    rows = {(p, s): v for p, s, v in within_probes(Z, y)}
    assert {('kmeans', 'nmi'), ('kmeans', 'purity'), ('linear', 'acc')} <= set(
        rows
    )
    assert ('fewlabel', 'n1_k1') in rows
    assert ('fewlabel', 'n1_k5') not in rows  # k > n is skipped
    assert all(v > 0.9 for v in rows.values())


def test_label_and_instance_retrieval_identity_map():
    """With the identity map, instance top-1 is 1 and label p@1 is ~1."""
    Z, y = _clusters()
    seen_i, seen_j = {0, 1, 2}, {1, 2, 3}
    lab = {
        (m, s): v
        for m, s, _, v in label_retrieval(Z, Z, y, y, seen_i, seen_j, 6, True)
    }
    assert lab[('label_p1', 'all')] > 0.95
    assert ('label_p1', 'both_unseen') in lab
    inst = {
        (m, s): v
        for m, s, _, v in instance_retrieval(Z, Z, y, seen_i, seen_j, 6)
    }
    assert inst[('inst_top1', 'all')] == 1.0
    assert inst[('inst_top10', 'shared')] == 1.0
    assert ('inst_top1', 'both_unseen') not in inst


def test_label_retrieval_drops_identical_row():
    """Aligned retrieval never returns the query's own row: 1 copy per class fails."""
    Z = np.eye(4)
    y = np.arange(4)  # every class has a single image
    rows = {
        (m, s): v
        for m, s, _, v in label_retrieval(Z, Z, y, y, {0, 1}, {2, 3}, 4, True)
    }
    assert rows[('label_p1', 'all')] == 0.0
    rows = {
        (m, s): v
        for m, s, _, v in label_retrieval(Z, Z, y, y, {0, 1}, {2, 3}, 4, False)
    }
    assert rows[('label_p1', 'all')] == 1.0
