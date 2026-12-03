"""k-nearest-neighbour probe (supervised, no training)."""

from __future__ import annotations

import numpy as np
from sklearn.neighbors import KNeighborsClassifier

from .base import BaseProbe


class KNNProbe(BaseProbe):
    """Majority vote of the ``k`` nearest labelled latents.

    Parameters
    ----------
    k : int
        Number of neighbours.
    metric : str, optional
        Distance; cosine suits CenterNorm latents on the unit sphere.
    """

    supervised = True

    def __init__(self, k: int = 5, metric: str = 'cosine'):
        self.k = k
        self.metric = metric
        self._clf = KNeighborsClassifier(
            n_neighbors=k, metric=metric, n_jobs=-1
        )

    def fit(self, Z, y=None):
        """Store the labelled references."""
        self._clf.fit(Z, y)
        return self

    def predict(self, Z):
        """Majority label among the ``k`` nearest references."""
        return self._clf.predict(Z)
