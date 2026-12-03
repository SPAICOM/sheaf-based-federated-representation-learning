"""Linear (softmax regression) probe."""

from __future__ import annotations

import numpy as np
import torch

from .base import BaseProbe


class LinearProbe(BaseProbe):
    """Softmax regression on z-scored latents, fitted with full-batch L-BFGS.

    The objective is convex, so there is no epoch loop: one L-BFGS run reaches
    the optimum of the cross-entropy plus a ridge penalty on the weights.

    Parameters
    ----------
    l2 : float, optional
        Ridge strength on the weights.
    max_iter : int, optional
        L-BFGS iterations.
    device : str, optional
        Torch device of the fit.
    """

    supervised = True

    def __init__(
        self, l2: float = 1e-3, max_iter: int = 200, device: str = 'cpu'
    ):
        self.l2 = l2
        self.max_iter = max_iter
        self.device = device

    def fit(self, Z, y=None):
        """Fit the weights on ``(Z, y)``."""
        self.mu_, self.sd_ = Z.mean(0), Z.std(0) + 1e-6
        x = self._prep(Z)
        self.classes_ = np.unique(y)
        yi = torch.from_numpy(np.searchsorted(self.classes_, y)).to(
            self.device
        )
        self.model_ = torch.nn.Linear(x.shape[1], len(self.classes_)).to(
            self.device
        )
        opt = torch.optim.LBFGS(
            self.model_.parameters(),
            max_iter=self.max_iter,
            line_search_fn='strong_wolfe',
        )

        def closure():
            opt.zero_grad()
            loss = (
                torch.nn.functional.cross_entropy(self.model_(x), yi)
                + self.l2 * self.model_.weight.pow(2).sum() / 2
            )
            loss.backward()
            return loss

        opt.step(closure)
        return self

    def _prep(self, Z):
        return (
            torch.from_numpy((Z - self.mu_) / self.sd_)
            .float()
            .to(self.device)
        )

    def predict(self, Z):
        """Most probable class of each row."""
        with torch.no_grad():
            idx = self.model_(self._prep(Z)).argmax(1).cpu().numpy()
        return self.classes_[idx]
