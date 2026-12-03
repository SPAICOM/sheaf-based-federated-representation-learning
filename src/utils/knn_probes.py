"""Cosine k-NN probes of the label information stored in a latent space.

Thin wrappers over :mod:`src.probing`: every probe is a cosine
:class:`~src.probing.KNNProbe` run through a two-fold protocol (fit on one
stratified half of the test split, score on the other, swap, pool).
"""

from __future__ import annotations

import numpy as np

from src.probing import KNNProbe, stratified_halves
from src.probing import few_label as _few_label
from src.probing import two_fold, within_groups

__all__ = ['few_label', 'knn_probe', 'stratified_halves', 'within_parity']


def _factories(ks: list[int]):
    return {k: (lambda k=k: KNNProbe(k)) for k in ks}


def knn_probe(Z: np.ndarray, y: np.ndarray, ks: list[int]) -> dict[int, float]:
    """Two-fold k-NN accuracy of ``y`` from the latents ``Z``.

    Parameters
    ----------
    Z : np.ndarray
        Latents, shape ``(n, d)``.
    y : np.ndarray
        Integer labels, shape ``(n,)``.
    ks : list[int]
        Numbers of neighbours.

    Returns
    -------
    dict[int, float]
        Accuracy (mean of the two folds) for each ``k``.
    """
    return two_fold(_factories(ks), Z, y)


def within_parity(
    Z: np.ndarray, y: np.ndarray, ks: list[int]
) -> dict[int, float]:
    """k-NN accuracy of the digit among images of the same parity.

    Separates the even digits among the even rows and the odd digits among the
    odd rows (chance 0.2 for 10 digits). The score pools both parity groups
    and both folds.

    Parameters
    ----------
    Z : np.ndarray
        Latents, shape ``(n, d)``.
    y : np.ndarray
        Digit labels in ``0..9``, shape ``(n,)``.
    ks : list[int]
        Numbers of neighbours.

    Returns
    -------
    dict[int, float]
        Pooled accuracy for each ``k``.
    """
    return within_groups(_factories(ks), Z, y, y % 2)


def few_label(
    Z: np.ndarray,
    y: np.ndarray,
    ns: list[int],
    ks: list[int],
    repeats: int,
    seed: int = 0,
) -> dict[tuple[int, int], tuple[float, float]]:
    """k-NN accuracy with only ``n`` labelled references per class.

    Pairs with ``k > n`` are skipped: the vote degenerates when there are
    fewer references per class than neighbours.

    Parameters
    ----------
    Z : np.ndarray
        Latents, shape ``(n_rows, d)``.
    y : np.ndarray
        Integer labels, shape ``(n_rows,)``.
    ns : list[int]
        References per class.
    ks : list[int]
        Numbers of neighbours.
    repeats : int
        Random reference draws per ``n`` and fold.
    seed : int, optional
        Seed of the reference draws.

    Returns
    -------
    dict[tuple[int, int], tuple[float, float]]
        ``(n, k) -> (mean, std)`` of the accuracy over folds and draws.
    """
    return _few_label(
        _factories(ks), Z, y, ns, repeats, seed, valid=lambda k, n: k <= n
    )
