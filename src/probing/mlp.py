"""Small MLP probe trained with mini-batch Adam."""

from __future__ import annotations

import numpy as np
import torch

from .base import BaseProbe


class MLPProbe(BaseProbe):
    """MLP classifier on z-scored latents.

    Parameters
    ----------
    hidden : tuple[int, ...], optional
        Hidden layer widths (ReLU between layers).
    epochs : int, optional
        Passes over the training latents.
    lr, weight_decay : float, optional
        Adam learning rate and weight decay.
    batch_size : int, optional
        Mini-batch size.
    seed : int, optional
        Seed of the initialisation and of the batch order.
    device : str, optional
        Torch device of the fit.
    """

    supervised = True

    def __init__(
        self,
        hidden: tuple[int, ...] = (256,),
        epochs: int = 100,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 256,
        seed: int = 0,
        device: str = 'cpu',
    ):
        self.hidden = tuple(hidden)
        self.epochs = epochs
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.seed = seed
        self.device = device

    def _prep(self, Z):
        return (
            torch.from_numpy((Z - self.mu_) / self.sd_)
            .float()
            .to(self.device)
        )

    def fit(self, Z, y=None):
        """Train the MLP on ``(Z, y)``."""
        torch.manual_seed(self.seed)
        self.mu_, self.sd_ = Z.mean(0), Z.std(0) + 1e-6
        x = self._prep(Z)
        self.classes_ = np.unique(y)
        yi = torch.from_numpy(np.searchsorted(self.classes_, y)).to(
            self.device
        )
        widths = [x.shape[1], *self.hidden]
        layers: list[torch.nn.Module] = []
        for a, b in zip(widths[:-1], widths[1:]):
            layers += [torch.nn.Linear(a, b), torch.nn.ReLU()]
        layers.append(torch.nn.Linear(widths[-1], len(self.classes_)))
        self.model_ = torch.nn.Sequential(*layers).to(self.device)
        opt = torch.optim.Adam(
            self.model_.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )
        gen = torch.Generator().manual_seed(self.seed)
        for _ in range(self.epochs):
            perm = torch.randperm(len(x), generator=gen).to(self.device)
            for i in range(0, len(x), self.batch_size):
                b = perm[i : i + self.batch_size]
                opt.zero_grad()
                torch.nn.functional.cross_entropy(
                    self.model_(x[b]), yi[b]
                ).backward()
                opt.step()
        return self

    def predict(self, Z):
        """Most probable class of each row."""
        with torch.no_grad():
            idx = self.model_(self._prep(Z)).argmax(1).cpu().numpy()
        return self.classes_[idx]
