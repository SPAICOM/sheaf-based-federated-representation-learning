"""Common interface of the latent-space probes."""

from __future__ import annotations

import numpy as np


class BaseProbe:
    """A probe fitted on frozen latents ``Z`` of shape ``(n, d)``.

    Supervised probes (``supervised = True``) are fitted on ``(Z, y)`` and
    predict labels; unsupervised ones ignore ``y`` at fit time and predict
    cluster ids. ``score`` is the probe's headline number in ``[0, 1]``:
    accuracy for supervised probes, NMI for clustering probes.
    """

    supervised: bool = True

    def fit(self, Z: np.ndarray, y: np.ndarray | None = None) -> BaseProbe:
        """Fit on the latents ``Z`` (and the labels ``y`` if supervised)."""
        raise NotImplementedError

    def predict(self, Z: np.ndarray) -> np.ndarray:
        """Predicted labels (or cluster ids) for the rows of ``Z``."""
        raise NotImplementedError

    def score(self, Z: np.ndarray, y: np.ndarray) -> float:
        """Accuracy of ``predict(Z)`` against ``y``."""
        return float((self.predict(Z) == np.asarray(y)).mean())
