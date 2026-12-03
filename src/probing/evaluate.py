"""Evaluation protocols that run any supervised probe.

All protocols cut the rows into two stratified halves, fit on one and score
on the other, swap, and pool the two scores. ``factories`` map a setting key
(e.g. ``k``) to a zero-argument callable returning a fresh probe.
"""

from __future__ import annotations

from collections.abc import Callable, Hashable

import numpy as np

from .base import BaseProbe

Factory = Callable[[], BaseProbe]


def stratified_halves(
    y: np.ndarray, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Split the rows in two halves with the same class proportions.

    Parameters
    ----------
    y : np.ndarray
        Integer labels, shape ``(n,)``.
    seed : int, optional
        Seed of the shuffle inside each class.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Disjoint row indices ``(a, b)`` covering all rows.
    """
    rng = np.random.default_rng(seed)
    a, b = [], []
    for c in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == c))
        a.append(idx[: len(idx) // 2])
        b.append(idx[len(idx) // 2 :])
    return np.concatenate(a), np.concatenate(b)


def two_fold(
    factories: dict[Hashable, Factory], Z: np.ndarray, y: np.ndarray
) -> dict[Hashable, float]:
    """Two-fold accuracy (mean of the two folds) for each probe."""
    a, b = stratified_halves(y)
    return {
        key: float(
            np.mean(
                [
                    make().fit(Z[f], y[f]).score(Z[s], y[s])
                    for f, s in ((a, b), (b, a))
                ]
            )
        )
        for key, make in factories.items()
    }


def within_groups(
    factories: dict[Hashable, Factory],
    Z: np.ndarray,
    y: np.ndarray,
    groups: np.ndarray,
) -> dict[Hashable, float]:
    """Accuracy of ``y`` among rows of the same group, pooled over groups.

    Each group is cut in two stratified halves; hits are pooled over groups
    and folds.
    """
    hits = dict.fromkeys(factories, 0)
    total = 0
    for g in np.unique(groups):
        m = groups == g
        Zg, yg = Z[m], y[m]
        a, b = stratified_halves(yg)
        for f, s in ((a, b), (b, a)):
            total += len(s)
            for key, make in factories.items():
                pred = make().fit(Zg[f], yg[f]).predict(Zg[s])
                hits[key] += int((pred == yg[s]).sum())
    return {key: hits[key] / total for key in factories}


def few_label(
    factories: dict[Hashable, Factory],
    Z: np.ndarray,
    y: np.ndarray,
    ns: list[int],
    repeats: int,
    seed: int = 0,
    valid: Callable[[Hashable, int], bool] | None = None,
) -> dict[tuple[int, Hashable], tuple[float, float]]:
    """Accuracy with only ``n`` labelled references per class.

    References are drawn from one half of the rows and scored on the other
    (then swapped), ``repeats`` random draws each.

    Parameters
    ----------
    factories : dict
        Probe factories by setting key.
    ns : list[int]
        References per class.
    repeats : int
        Random reference draws per ``n`` and fold.
    seed : int, optional
        Seed of the reference draws.
    valid : callable, optional
        ``valid(key, n)``; pairs returning False are skipped.

    Returns
    -------
    dict
        ``(n, key) -> (mean, std)`` over folds and draws.
    """
    a, b = stratified_halves(y)
    classes = np.unique(y)
    rng = np.random.default_rng(seed)
    scores: dict[tuple[int, Hashable], list[float]] = {}
    for f, s in ((a, b), (b, a)):
        by_class = {c: f[y[f] == c] for c in classes}
        for n in ns:
            for _ in range(repeats):
                ref = np.concatenate(
                    [
                        rng.choice(by_class[c], n, replace=False)
                        for c in classes
                    ]
                )
                for key, make in factories.items():
                    if valid is not None and not valid(key, n):
                        continue
                    pred = make().fit(Z[ref], y[ref]).predict(Z[s])
                    scores.setdefault((n, key), []).append(
                        float((pred == y[s]).mean())
                    )
    return {
        key: (float(np.mean(v)), float(np.std(v))) for key, v in scores.items()
    }
