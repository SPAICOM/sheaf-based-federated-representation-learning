r"""t-SNE of the test latents of every pair of agents of a benchmark of tab:main.

One PDF per (method, edge): results/<project>/figures/tsne/seed<s>/<method>_agents<i><j>.pdf.
Each row is one direction sender -> receiver, drawn in the receiver's latent space:

    receiver's own latents | sender's latents, mapped | both

The first row of the edge (i, j) is j -> i and the second i -> j, so sender and receiver
swap between rows. The three panels of a row share one t-SNE, fitted on both clouds together. Runs are
loaded and mapped as in scripts/rescore_hetero.py (post-hoc Procrustes maps fitted on the
pilots, so the plots follow the protocol of the table). Every figure of a project plots
the same test rows, the same number per class. A point has a black edge if the agent that
encoded it never trained on its class: circles for the receiver, triangles for the sender. The accuracies in the row titles are the receiver's decoder on the
mapped latents of the whole test set. t-SNE shows which clusters overlap, not distances.

Needs the final checkpoint of every run in checkpoints/<project>/;
``--list`` prints the run ids and which checkpoints are missing.

    uv run python scripts/plot_tsne_pairs.py --list
    uv run python scripts/plot_tsne_pairs.py femnist_4agents_shift cifar10_4agents_full
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from rescore_hetero import METHODS, bind_posthoc, encode, load  # noqa: E402

from src.communication.alignment_mixin import (  # noqa: E402
    PostTrainingAlignmentMixin,
)
from src.utils import store  # noqa: E402

PROJECTS = ('femnist_4agents_shift', 'cifar10_4agents_full')
CIFAR_CLASSES = (
    'plane',
    'car',
    'bird',
    'cat',
    'deer',
    'dog',
    'frog',
    'horse',
    'ship',
    'truck',
)


def find_run(api, project: str, method: str, seed: int):
    """Newest finished run of the method's group at this seed, or None."""
    path = f'{api.default_entity}/{project}'
    found = []
    for listed in api.runs(
        path, filters={'group': method, 'state': 'finished'}
    ):
        run = api.run(f'{path}/{listed.id}')  # listings carry no config
        if run.config.get('seed') == seed:
            found.append(run)
    if not found:
        return None
    found.sort(key=lambda r: r.created_at)
    if len(found) > 1:
        ids = ', '.join(r.id for r in found)
        print(f'{project} {method}: runs {ids}, using the newest')
    return found[-1]


def has_checkpoint(project: str, run_id: str) -> bool:
    """Whether the run's checkpoint is on this machine."""
    return store.checkpoint(project, run_id) is not None


def rows_per_class(y: np.ndarray, n: int) -> np.ndarray:
    """Pick up to ``n`` rows of every class, the same ones at every call."""
    rng = np.random.default_rng(0)
    picked = []
    for c in np.unique(y):
        idx = np.flatnonzero(y == c)
        picked.append(rng.choice(idx, min(n, len(idx)), replace=False))
    return np.sort(np.concatenate(picked))


def tsne(x: np.ndarray, perplexity: float) -> np.ndarray:
    """2-D t-SNE, after a PCA to at most 50 dimensions."""
    x = PCA(n_components=min(50, x.shape[1]), random_state=0).fit_transform(x)
    return TSNE(
        n_components=2, perplexity=perplexity, init='pca', random_state=0
    ).fit_transform(x)


@torch.no_grad()
def collect(run, project: str, device: str) -> dict:
    """Test latents of every agent, own and mapped onto every neighbour."""
    orch, dm, _ = load(run, project, device)
    agents = {int(k): a for k, a in orch.agents.items()}
    neighbors = {
        int(k): {int(n) for n in v} for k, v in orch.hparams.neighbors.items()
    }
    # ComFed communicates through its own projections, no post-hoc map
    native = hasattr(orch, 'projection_matrices') and not isinstance(
        orch, PostTrainingAlignmentMixin
    )
    if not native:
        bind_posthoc(orch)
        if not orch._fit_alignment_maps(dm):
            raise RuntimeError(f'{run.id}: no post-hoc map fitted')
    own, y = {}, None
    for i, agent in agents.items():
        agent.eval()
        z, labels = encode(agent, dm.test_datasets[i], device)
        if y is not None and not torch.equal(y, labels):
            raise ValueError(f'{run.id}: test sets differ across agents')
        own[i], y = z, labels
    mapped, pred = {}, {}
    for s, receivers in neighbors.items():
        for r in receivers - {s}:
            z = orch.send_message(s, r, own[s]).float()
            mapped[s, r] = z.cpu().numpy()
            pred[s, r] = agents[r].decoder(z).argmax(1).cpu().numpy()
    y = y.cpu().numpy()

    # sanity check: the same pooled accuracy as the stored score of the run
    comm = np.mean([(p == y).mean() for p in pred.values()])
    scored = (store.load_score(project, run.id) or {}).get('comm')
    print(
        f'  comm {comm:.4f}, '
        + ('run not scored' if scored is None else f'scored {scored:.4f}')
    )
    return {
        'own': {i: z.cpu().numpy() for i, z in own.items()},
        'mapped': mapped,
        'pred': pred,
        'y': y,
        'classes': {
            int(i): {int(c) for c in cs}
            for i, cs in orch._resolve_agent_target_classes().items()
        },
        'edges': sorted(
            {
                tuple(sorted((i, j)))
                for i in neighbors
                for j in neighbors[i] - {i}
            }
        ),
    }


def accuracy(pred: np.ndarray, y: np.ndarray, classes: set) -> str:
    """Accuracy (%) on the rows of the given classes, '--' if there are none."""
    mask = np.isin(y, list(classes))
    return (
        f'{100 * (pred[mask] == y[mask]).mean():.1f}' if mask.any() else '--'
    )


def scatter(ax, p, y, marker: str, unseen: set) -> None:
    """Points coloured by class; classes in ``unseen`` get a black edge."""
    colors = plt.cm.tab10(y % 10)
    marked = np.isin(y, list(unseen))
    for mask, size, edge, width in (
        (~marked, 7, 'none', 0.0),
        (marked, 11, 'black', 0.35),
    ):
        ax.scatter(
            p[mask, 0],
            p[mask, 1],
            s=size,
            c=colors[mask],
            marker=marker,
            edgecolors=edge,
            linewidths=width,
            alpha=0.8,
            rasterized=True,
        )


def figure(data: dict, edge: tuple, idx, names, title: str, args, path: Path):
    """Draw the two directions of one edge, three panels each."""
    i, j = edge
    y = data['y'][idx]
    fig, axes = plt.subplots(2, 3, figsize=(13, 9.2))
    for row, (s, r) in zip(axes, ((j, i), (i, j))):
        cs, cr = data['classes'][s], data['classes'][r]
        own, mapped = data['own'][r][idx], data['mapped'][s, r][idx]
        xy = tsne(np.concatenate([own, mapped]), args.perplexity)
        p_own, p_map = xy[: len(idx)], xy[len(idx) :]
        unseen_s = set(range(len(names))) - cs
        unseen_r = set(range(len(names))) - cr
        scatter(row[0], p_own, y, 'o', unseen_r)
        scatter(row[1], p_map, y, '^', unseen_s)
        scatter(row[2], p_own, y, 'o', unseen_r)
        scatter(row[2], p_map, y, '^', unseen_s)
        pred = data['pred'][s, r]
        only_r = ', '.join(names[c] for c in sorted(cr - cs)) or 'none'
        row[0].set_title(f'agent {r}, own latents', fontsize=10)
        row[1].set_title(f'agent {s} mapped into agent {r}', fontsize=10)
        row[2].set_title('both', fontsize=10)
        row[0].set_ylabel(
            f'{s} → {r}\n'
            rf'comm. on $C_{r}$: {accuracy(pred, data["y"], cr)}%'
            '\n'
            rf'on $C_{r}\setminus C_{s}$ ({only_r}): '
            f'{accuracy(pred, data["y"], cr - cs)}%',
            fontsize=9,
        )
        lim_x = (xy[:, 0].min() - 3, xy[:, 0].max() + 3)
        lim_y = (xy[:, 1].min() - 3, xy[:, 1].max() + 3)
        for ax in row:
            ax.set_xlim(lim_x)
            ax.set_ylim(lim_y)
            ax.set_xticks([])
            ax.set_yticks([])
    handles = [
        plt.Line2D([], [], ls='', marker='o', color=plt.cm.tab10(c), label=n)
        for c, n in enumerate(names)
    ]
    handles += [
        plt.Line2D([], [], ls='', marker='o', color='0.6', label='receiver'),
        plt.Line2D([], [], ls='', marker='^', color='0.6', label='sender'),
        plt.Line2D(
            [],
            [],
            ls='',
            marker='^',
            color='0.6',
            markeredgecolor='black',
            label='class unseen by sender',
        ),
        plt.Line2D(
            [],
            [],
            ls='',
            marker='o',
            color='0.6',
            markeredgecolor='black',
            label='class unseen by receiver',
        ),
    ]
    fig.legend(
        handles=handles,
        loc='lower center',
        ncol=7,
        fontsize=9,
        frameon=False,
    )
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 0.96))
    fig.savefig(path, dpi=250)
    plt.close(fig)
    print(f'  -> {path}', flush=True)


def main() -> int:
    """Plot every edge of every (project, method); 1 if a run was skipped."""
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('projects', nargs='*', default=list(PROJECTS))
    p.add_argument('--methods', default='non_cooperative,di_sheaf_frl')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--per-class', type=int, default=200, help='test rows')
    p.add_argument('--perplexity', type=float, default=30)
    p.add_argument(
        '--out', type=Path, default=ROOT / 'results', help='results root'
    )
    p.add_argument(
        '--list',
        action='store_true',
        help='print run ids and checkpoint paths, plot nothing',
    )
    args = p.parse_args()

    api = store.Api()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    skipped = []
    for project in args.projects:
        for method in args.methods.split(','):
            run = find_run(api, project, method, args.seed)
            if run is None:
                print(f'{project} {method} seed {args.seed}: no finished run')
                skipped.append(f'{project}/{method}')
                continue
            here = has_checkpoint(project, run.id)
            print(
                f'{project} {method} seed {args.seed}: run {run.id}, '
                f'checkpoint ' + ('found' if here else 'MISSING'),
                flush=True,
            )
            if not here:
                skipped.append(f'{project}/{method}')
            if args.list or not here:
                continue
            data = collect(run, project, device)
            idx = rows_per_class(data['y'], args.per_class)
            n_classes = int(data['y'].max()) + 1
            names = (
                CIFAR_CLASSES
                if project.startswith('cifar10')
                else tuple(str(c) for c in range(n_classes))
            )
            out = args.out / project / 'figures' / 'tsne' / f'seed{args.seed}'
            out.mkdir(parents=True, exist_ok=True)
            for i, j in data['edges']:
                title = (
                    f'{METHODS.get(method, method)}, {project}, seed '
                    f'{args.seed} (run {run.id}): agents {i} and {j}, '
                    f'{len(idx)} test samples'
                )
                figure(
                    data,
                    (i, j),
                    idx,
                    names,
                    title,
                    args,
                    out / f'{method}_agents{i}{j}.pdf',
                )
    return 1 if skipped and not args.list else 0


if __name__ == '__main__':
    sys.exit(main())
