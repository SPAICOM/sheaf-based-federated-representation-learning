"""Private and post-communication probe accuracies of a multi-agent benchmark.

The test split (same rows for every agent) is cut into two stratified halves A / B. A probe
is fitted on one half and scored on the other, then the halves swap and the hits are pooled:

``private``
    agent ``i``: fitted on ``i``'s own latents, scored on ``i``'s own latents (other half).
``comm``
    directed edge ``i -> j``: fitted on the *receiver's* own latents, scored on the sender's
    latents mapped into the receiver's space. Fit and query rows are disjoint, so the receiver
    never holds the query image.

Labels of every class are available at probe time; only the scored rows are restricted to a
class scope (``C_i``: classes agent ``i`` trained on):

``private``  ``all`` | ``seen`` (``C_i``) | ``unseen`` (not ``C_i``)
``comm``     ``all`` | ``both`` (``C_i ∩ C_j``) | ``tx_only`` (``C_i \\ C_j``) | ``rx_only`` (``C_j \\ C_i``)

Hits are pooled over agents / edges. Result keys are ``<probe>_<private|comm>_<scope>``.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping

import numpy as np

from .base import BaseProbe
from .evaluate import stratified_halves
from .knn import KNNProbe
from .linear import LinearProbe

PRIVATE_SCOPES = ('all', 'seen', 'unseen')
COMM_SCOPES = ('all', 'both', 'tx_only', 'rx_only')
PROBES: dict[str, Callable[[str], BaseProbe]] = {
    'knn': lambda device: KNNProbe(5),
    'linear': lambda device: LinearProbe(device=device),
}


def scope_masks(
    y: np.ndarray, rx: Iterable[int], tx: Iterable[int] | None = None
) -> dict[str, np.ndarray]:
    """Boolean row masks of the class scopes; ``tx=None`` gives the private scopes of ``rx``."""
    in_rx = np.isin(y, sorted(rx))
    everything = np.ones_like(in_rx)
    if tx is None:
        return {'all': everything, 'seen': in_rx, 'unseen': ~in_rx}
    in_tx = np.isin(y, sorted(tx))
    return {
        'all': everything,
        'both': in_tx & in_rx,
        'tx_only': in_tx & ~in_rx,
        'rx_only': in_rx & ~in_tx,
    }


def probe_accuracies(
    own: Mapping[int, np.ndarray],
    mapped: Mapping[tuple[int, int], np.ndarray],
    y: np.ndarray,
    classes: Mapping[int, Iterable[int]],
    device: str = 'cpu',
) -> dict[str, float]:
    """Pooled probe accuracies per probe, kind (private / comm) and class scope.

    Parameters
    ----------
    own : Mapping[int, np.ndarray]
        Test latents of each agent, ``(n, d_i)``.
    mapped : Mapping[tuple[int, int], np.ndarray]
        ``(i, j) -> `` test latents of sender ``i`` mapped into receiver ``j``'s space,
        ``(n, d_j)``; one entry per directed edge.
    y : np.ndarray
        Test labels, shape ``(n,)``, common to all agents.
    classes : Mapping[int, Iterable[int]]
        Classes each agent trained on.
    device : str, optional
        Torch device of the linear probe.

    Returns
    -------
    dict[str, float]
        ``<probe>_<kind>_<scope>`` -> accuracy; scopes without rows are left out.
    """
    y = np.asarray(y)
    halves = stratified_halves(y)
    hits: dict[str, list[int]] = defaultdict(lambda: [0, 0])

    def pool(kind, fit_Z, query_Z, rx, tx=None):
        for fit, query in (halves, halves[::-1]):
            masks = scope_masks(y[query], rx, tx)
            for name, make in PROBES.items():
                pred = make(device).fit(fit_Z[fit], y[fit]).predict(query_Z[query])
                correct = pred == y[query]
                for scope, mask in masks.items():
                    h = hits[f'{name}_{kind}_{scope}']
                    h[0] += int(correct[mask].sum())
                    h[1] += int(mask.sum())

    for i, Z in own.items():
        pool('private', Z, Z, classes[i])
    for (i, j), Z in mapped.items():
        pool('comm', own[j], Z, classes[j], classes[i])
    return {key: ok / n for key, (ok, n) in hits.items() if n}
