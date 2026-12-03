"""Probes of the information stored in frozen latent spaces.

Supervised probes (:class:`KNNProbe`, :class:`LinearProbe`, :class:`MLPProbe`)
are fitted on labelled latents; the unsupervised :class:`KMeansProbe` is fitted
on latents alone. :mod:`.evaluate` holds the protocols (two-fold, within-group,
few-label) that run any supervised probe.
"""

from .base import BaseProbe
from .benchmark import probe_accuracies, scope_masks
from .evaluate import few_label, stratified_halves, two_fold, within_groups
from .kmeans import KMeansProbe, l2_normalize
from .knn import KNNProbe
from .linear import LinearProbe
from .mlp import MLPProbe

__all__ = [
    'BaseProbe',
    'KNNProbe',
    'KMeansProbe',
    'LinearProbe',
    'MLPProbe',
    'probe_accuracies',
    'scope_masks',
    'few_label',
    'l2_normalize',
    'stratified_halves',
    'two_fold',
    'within_groups',
]
