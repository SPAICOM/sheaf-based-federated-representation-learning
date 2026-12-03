"""k-means probe (unsupervised: no labels at fit time)."""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score

from .base import BaseProbe


def l2_normalize(a: np.ndarray) -> np.ndarray:
    """L2-normalise the rows of ``a`` (zero rows stay zero)."""
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


class KMeansProbe(BaseProbe):
    """Cluster the latents and compare the clusters to the labels.

    Parameters
    ----------
    n_clusters : int
        Number of clusters (usually the number of classes).
    normalize : bool, optional
        Project the rows on the unit sphere first (cosine geometry).
    n_init, seed : int, optional
        k-means restarts and seed.
    """

    supervised = False

    def __init__(
        self,
        n_clusters: int,
        normalize: bool = True,
        n_init: int = 3,
        seed: int = 0,
    ):
        self.n_clusters = n_clusters
        self.normalize = normalize
        self._km = KMeans(n_clusters, n_init=n_init, random_state=seed)

    def _prep(self, Z):
        return l2_normalize(Z) if self.normalize else Z

    def fit(self, Z, y=None):
        """Cluster ``Z``; ``y`` is ignored."""
        self._km.fit(self._prep(Z))
        return self

    def predict(self, Z):
        """Cluster id of each row."""
        return self._km.predict(self._prep(Z))

    def score(self, Z, y):
        """Normalised mutual information between clusters and labels."""
        return float(normalized_mutual_info_score(y, self.predict(Z)))

    def purity(self, Z, y) -> float:
        """Share of rows whose label is the majority label of their cluster."""
        y = np.asarray(y)
        lab = self.predict(Z)
        hit = sum(np.bincount(y[lab == g]).max() for g in np.unique(lab))
        return float(hit / len(y))
