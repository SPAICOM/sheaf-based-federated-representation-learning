"""Probes of how well an agent's latent space organises classes it never trained on.

Two families, both offline (no training, no wandb):

* within-agent: few-label k-NN, k-means (NMI / purity) and a linear probe on one
  agent's own test latents (:func:`within_probes`);
* cross-agent retrieval: queries from a sender, already mapped into the receiver's
  space, searched against the receiver's own test latents (:func:`label_retrieval`,
  :func:`instance_retrieval`).

Query classes are split by who trained on them, with ``i`` the sender and ``j`` the
receiver: ``shared`` (both), ``recv_unseen`` (sender trained, receiver did not),
``send_unseen`` (receiver trained, sender did not) and ``both_unseen``.
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score

from .knn_probes import few_label, stratified_halves

NS, KS, REPEATS = [1, 5, 10], [1, 5], 5


def unit(a: np.ndarray) -> np.ndarray:
    """L2-normalise the rows of ``a`` (zero rows stay zero)."""
    return a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)


def linear_acc(
    Ztr: np.ndarray,
    ytr: np.ndarray,
    Zte: np.ndarray,
    yte: np.ndarray,
    l2: float = 1e-3,
    device: str = 'cpu',
) -> float:
    """Test accuracy of a softmax regression (L-BFGS) on z-scored features.

    Parameters
    ----------
    Ztr, Zte : np.ndarray
        Train / test latents, shapes ``(n_tr, d)`` and ``(n_te, d)``.
    ytr, yte : np.ndarray
        Integer labels of the two sets.
    l2 : float, optional
        Ridge strength on the weights.
    device : str, optional
        Torch device of the fit.

    Returns
    -------
    float
        Accuracy on ``(Zte, yte)``.
    """
    mu, sd = Ztr.mean(0), Ztr.std(0) + 1e-6
    xtr = torch.from_numpy((Ztr - mu) / sd).float().to(device)
    xte = torch.from_numpy((Zte - mu) / sd).float().to(device)
    cls = np.unique(ytr)
    ytr_i = torch.from_numpy(np.searchsorted(cls, ytr)).to(device)
    lin = torch.nn.Linear(xtr.shape[1], len(cls)).to(device)
    opt = torch.optim.LBFGS(
        lin.parameters(), max_iter=200, line_search_fn='strong_wolfe'
    )

    def closure():
        opt.zero_grad()
        loss = (
            torch.nn.functional.cross_entropy(lin(xtr), ytr_i)
            + l2 * lin.weight.pow(2).sum() / 2
        )
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        pred = cls[lin(xte).argmax(1).cpu().numpy()]
    return float((pred == yte).mean())


def within_probes(
    Z: np.ndarray, y: np.ndarray, device: str = 'cpu'
) -> list[tuple[str, str, float]]:
    """Few-label k-NN, k-means and linear probes on one latent matrix.

    Parameters
    ----------
    Z : np.ndarray
        Latents, shape ``(n, d)``.
    y : np.ndarray
        Integer labels, shape ``(n,)``.
    device : str, optional
        Torch device of the linear probe.

    Returns
    -------
    list[tuple[str, str, float]]
        ``(probe, setting, value)`` rows: ``fewlabel`` ``n{n}_k{k}`` (n labelled
        references per class), ``kmeans`` ``nmi`` / ``purity`` (k = number of
        classes, no labels at probe time) and ``linear`` ``acc`` (two stratified
        halves).
    """
    out = [
        ('fewlabel', f'n{n}_k{k}', m)
        for (n, k), (m, _) in few_label(Z, y, NS, KS, REPEATS).items()
    ]
    lab = KMeans(len(np.unique(y)), n_init=3, random_state=0).fit_predict(
        unit(Z)
    )
    out.append(('kmeans', 'nmi', normalized_mutual_info_score(y, lab)))
    purity = sum(np.bincount(y[lab == g]).max() for g in np.unique(lab))
    out.append(('kmeans', 'purity', purity / len(y)))
    a, b = stratified_halves(y)
    accs = [
        linear_acc(Z[f], y[f], Z[s], y[s], device=device)
        for f, s in ((a, b), (b, a))
    ]
    out.append(('linear', 'acc', float(np.mean(accs))))
    return out


def query_scopes(
    y: np.ndarray,
    seen_i: set[int],
    seen_j: set[int],
    n_classes: int,
    both_unseen: bool = True,
) -> dict[str, np.ndarray]:
    """Boolean row masks of the query classes split by sender i / receiver j.

    Parameters
    ----------
    y : np.ndarray
        Labels of the sender's query rows.
    seen_i, seen_j : set[int]
        Classes the sender / receiver trained on.
    n_classes : int
        Total number of classes.
    both_unseen : bool, optional
        Include the ``both_unseen`` scope (label retrieval only).

    Returns
    -------
    dict[str, np.ndarray]
        Scope name to mask; scopes with no class are still present (empty mask).
    """
    scopes = {
        'all': np.ones(len(y), bool),
        'shared': np.isin(y, sorted(seen_i & seen_j)),
        'recv_unseen': np.isin(y, sorted(seen_i - seen_j)),
        'send_unseen': np.isin(y, sorted(seen_j - seen_i)),
    }
    if both_unseen:
        rest = set(range(n_classes)) - seen_i - seen_j
        scopes['both_unseen'] = np.isin(y, sorted(rest))
    return scopes


def _topk(q: np.ndarray, g: np.ndarray, drop_identical: bool, device: str):
    sim = torch.from_numpy(q).to(device) @ torch.from_numpy(g).to(device).T
    if drop_identical:
        n = torch.arange(sim.shape[0], device=sim.device)
        sim[n, n] = -2.0
    return sim.topk(min(10, sim.shape[1]), dim=1).indices.cpu().numpy()


def label_retrieval(
    q: np.ndarray,
    g: np.ndarray,
    y_q: np.ndarray,
    y_g: np.ndarray,
    seen_i: set[int],
    seen_j: set[int],
    n_classes: int,
    aligned: bool,
    device: str = 'cpu',
) -> list[tuple[str, str, int, float]]:
    """Return label precision of cosine retrieval in the receiver's gallery.

    Parameters
    ----------
    q : np.ndarray
        Unit-norm queries (sender latents mapped into the receiver space), ``(n, d)``.
    g : np.ndarray
        Unit-norm gallery (receiver's own test latents), ``(m, d)``.
    y_q, y_g : np.ndarray
        Labels of queries and gallery.
    seen_i, seen_j : set[int]
        Classes the sender / receiver trained on.
    n_classes : int
        Total number of classes.
    aligned : bool
        Row ``r`` of ``q`` and of ``g`` is the same image: the identical row is
        removed from the gallery.
    device : str, optional
        Torch device of the similarity matrix.

    Returns
    -------
    list[tuple[str, str, int, float]]
        ``(metric, scope, n_queries, value)`` for ``label_p1`` (nearest neighbour
        has the query class) and ``label_p10`` (fraction of the 10 nearest that do).
    """
    top = _topk(q, g, aligned, device)
    hit = y_g[top] == y_q[:, None]
    p1, p10 = hit[:, 0], hit.mean(1)
    rows = []
    for sc, m in query_scopes(y_q, seen_i, seen_j, n_classes).items():
        if m.any():
            rows.append(('label_p1', sc, int(m.sum()), float(p1[m].mean())))
            rows.append(('label_p10', sc, int(m.sum()), float(p10[m].mean())))
    return rows


def instance_retrieval(
    q: np.ndarray,
    g: np.ndarray,
    y_q: np.ndarray,
    seen_i: set[int],
    seen_j: set[int],
    n_classes: int,
    device: str = 'cpu',
) -> list[tuple[str, str, int, float]]:
    """Return instance top-k: is the same image among the receiver's nearest neighbours.

    Requires ``q`` and ``g`` row-aligned (row ``r`` is the same image in both);
    the identical row is *kept* in the gallery.

    Parameters
    ----------
    q, g : np.ndarray
        Unit-norm mapped queries and receiver gallery, both ``(n, d)``.
    y_q : np.ndarray
        Labels of the query rows.
    seen_i, seen_j : set[int]
        Classes the sender / receiver trained on.
    n_classes : int
        Total number of classes.
    device : str, optional
        Torch device of the similarity matrix.

    Returns
    -------
    list[tuple[str, str, int, float]]
        ``(metric, scope, n_queries, value)`` for ``inst_top1`` and ``inst_top10``
        (``both_unseen`` is not scored).
    """
    top = _topk(q, g, False, device)
    idx = np.arange(len(q))[:, None]
    rows = []
    scopes = query_scopes(y_q, seen_i, seen_j, n_classes, both_unseen=False)
    for sc, m in scopes.items():
        if m.any():
            rows.append(
                (
                    'inst_top1',
                    sc,
                    int(m.sum()),
                    float((top[:, :1] == idx)[m].mean()),
                )
            )
            rows.append(
                (
                    'inst_top10',
                    sc,
                    int(m.sum()),
                    float((top == idx).any(1)[m].mean()),
                )
            )
    return rows
