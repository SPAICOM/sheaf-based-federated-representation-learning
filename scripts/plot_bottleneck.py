r"""Accuracy vs bottleneck dimension, two agents (latent d / d/2), every method.

Reads the finished runs of ``just train-compression`` (wandb project
<dataset>_2agents_bottleneck, one group per method) from the wandb remote and
plots test accuracies against the latent dimension d of agent 0 (agent 1 has
d/2), mean ± sd over seeds, in the look of the paper's pilot ablation figure
(results/ablation/pilot_ablation.pdf). C_k = classes agent k trained on; i receives
from the sender j:

  bottleneck_split.{pdf,png}     the paper's fig:compression: (a) comm on C_i \ C_j,
                                 (b) comm on C_i ∩ C_j, (c) private on C_i
  bottleneck_rx_seen.{pdf,png}   same with (b) comm on C_i
  bottleneck.{pdf,png}           communication, private, comm on receiver-only classes
  bottleneck_rx_scope.{pdf,png}  communication on every class the receiver trained on,
                                 and on the classes only the receiver trained on

Class scopes are the ones of src/utils/class_scope.py (micro-averaged over the
two directed edges). "Seen by Rx" pools the scopes both_seen and
tx_unseen_rx_seen with their logged sample counts. ComFed communicates through
its own projections and logs no scopes in training: its scoped accuracies come
from the re-scoring cache results/<project>/rescore/<run_id>.json, which
``just figure-compression`` fills first (``rescore_hetero.py <project> --groups comfed``).

Only the latent dims the config still sweeps are plotted. Writes everything plus the
table bottleneck.md to results/<project>/.

    uv run python scripts/plot_bottleneck.py femnist
"""

import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import wandb
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils.plotting import use_style  # noqa: E402

# config name (= wandb group) -> (label, colour), in legend order. Non-coop orange and
# DiSheafFRL blue as in the pilot ablation; Non-coop the only dotted line.
METHODS = {
    'non_cooperative': ('Non-coop', 'tab:orange'),
    'di_sheaf_frl': ('DiSheafFRL', 'tab:blue'),
    'sheaf_frl': ('SheafFRL', 'tab:green'),
    'sheaf_fmtl': ('Sheaf-FMTL', 'tab:purple'),
    'comfed': ('ComFed', 'tab:red'),
    'fedproto': ('FedProto', 'tab:brown'),
    'fedmuscle': ('FedMuscle', 'tab:pink'),
    'fedre': ('FedRE', 'tab:gray'),
}
# metric -> (panel title, markdown column)
TITLES = {
    'comm': ('Communication accuracy', 'comm'),
    'private': ('Private accuracy', 'private'),
    'comm_rx_seen': (r'Comm. accuracy on $\mathcal{C}_i$', 'comm on C_i'),
    'comm_rx_only': (
        r'Comm. accuracy on $\mathcal{C}_i \setminus \mathcal{C}_j$',
        'comm on C_i \\ C_j',
    ),
    'comm_both_seen': (
        r'Comm. accuracy on $\mathcal{C}_i \cap \mathcal{C}_j$',
        'comm on C_i ∩ C_j',
    ),
    'private_seen': (r'Private accuracy on $\mathcal{C}_i$', 'private on C_i'),
}
FIGURES = {
    'bottleneck_split': ('comm_rx_only', 'comm_both_seen', 'private_seen'),
    'bottleneck_rx_seen': ('comm_rx_only', 'comm_rx_seen', 'private_seen'),
    'bottleneck': ('comm', 'private', 'comm_rx_only'),
    'bottleneck_rx_scope': ('comm_rx_seen', 'comm_rx_only'),
}
S = 'test/scope/'


def latent_dim(config: dict, agent: int) -> int:
    """Width of the last encoder stage of one agent (wandb stores int keys as str)."""
    agents = config['model']['agents']
    return int(
        agents.get(str(agent), agents.get(agent))['encoder_hidden_dims'][-1]
    )


def scoped(summary, cache: Path) -> dict[str, float]:
    """Scoped accuracies (src/utils/class_scope.py), NaN if unavailable."""
    nb, nr = (
        summary.get(S + 'n_comm_both_seen'),
        summary.get(S + 'n_comm_tx_unseen_rx_seen'),
    )
    if nb is not None and nr is not None:
        both, rx_only = (
            summary[S + 'comm_both_seen'],
            summary[S + 'comm_tx_unseen_rx_seen'],
        )
        return {
            'comm_rx_seen': (both * nb + rx_only * nr) / (nb + nr),
            'comm_rx_only': rx_only,
            'comm_both_seen': both,
            'private_seen': summary.get(S + 'private_seen', float('nan')),
        }
    keys = ('comm_rx_seen', 'comm_rx_only', 'comm_both_seen', 'private_seen')
    if cache.exists():  # ComFed: re-scored with its own projections
        res = json.loads(cache.read_text())
        return {k: res.get(k, float('nan')) for k in keys}
    return dict.fromkeys(keys, float('nan'))


def swept_dims(project: str) -> set[int]:
    """Latent dims d the experiment config sweeps (its bottleneck axis, e.g. d8,d16,d32,d64)."""
    params = OmegaConf.load(
        ROOT / 'config' / 'hydra' / f'{project}.yaml'
    ).hydra.sweeper.params
    axis = next(k for k in params if k not in ('orchestrator', 'seed'))
    return {int(v.lstrip('d')) for v in str(params[axis]).split(',')}


def load_runs(project: str) -> pd.DataFrame:
    """One row per finished run: method, d, seed, accuracies in %."""
    api = wandb.Api()
    if project not in {p.name for p in api.projects(api.default_entity)}:
        raise SystemExit(
            f'{api.default_entity}/{project} does not exist yet: run `just train-compression` first'
        )
    rows = []
    path = f'{api.default_entity}/{project}'
    for listed in api.runs(path, filters={'state': 'finished'}):
        if listed.group not in METHODS:
            continue
        run = api.run(f'{path}/{listed.id}')  # listings carry no config
        acc = {
            'comm': run.summary.get('test/avg_comm_task_perf', float('nan')),
            'private': run.summary.get(
                'test/avg_private_task_perf', float('nan')
            ),
            **scoped(
                run.summary,
                ROOT / 'results' / project / 'rescore' / f'{run.id}.json',
            ),
        }
        if pd.isna(acc['comm_rx_only']):
            print(
                f'{run.group} {run.id}: no class-scope accuracies (not re-scored)'
            )
        rows.append(
            {
                'method': run.group,
                'd': latent_dim(run.config, agent=0),
                'seed': run.config['seed'],
                'created': run.created_at,
                **{k: 100 * v for k, v in acc.items()},
            }
        )
    if not rows:
        raise SystemExit(f'no finished runs with a method group in {project}')
    runs = pd.DataFrame(rows)
    runs = runs[
        runs['d'].isin(swept_dims(project))
    ]  # runs at dims dropped from the sweep
    # a re-run of the same cell replaces the older one
    return runs.sort_values('created').drop_duplicates(
        ['method', 'd', 'seed'], keep='last'
    )


def plot(stats: pd.DataFrame, ds: list[int], keys: tuple, path: Path) -> None:
    """One panel per metric against d, mean ± sd over seeds, shared legend on top."""
    fig, axs = plt.subplots(1, len(keys), figsize=(2.3 * len(keys), 2.9))
    for n, (ax, metric) in enumerate(zip(axs, keys, strict=True)):
        for method, (label, color) in METHODS.items():
            if method not in stats.index.get_level_values('method'):
                continue
            s = stats.loc[method, metric].dropna(subset=['mean'])
            std = s['std'].fillna(0)
            ax.errorbar(
                s.index,
                s['mean'],
                # no run exceeds 100%: stop the upper bar there (lower bar = full sd)
                yerr=[std, (s['mean'] + std).clip(upper=100) - s['mean']],
                color=color,
                ls=':' if method == 'non_cooperative' else '-',
                marker='o',
                capsize=2,
                label=label,
            )
        ax.set_xscale('log', base=2)
        ax.set_xticks(ds, [f'{d}/{d // 2}' for d in ds], rotation=45)
        ax.minorticks_off()
        ax.set_title(f'({"abc"[n]}) {TITLES[metric][0]}')
        ax.set_xlabel('Latent dimension')
    handles, labels = axs[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc='upper center',
        bbox_to_anchor=(0.5, 1.0),
        ncol=4,
        frameon=False,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.9))  # room for the legend on top
    for ext in ('png', 'pdf'):
        fig.savefig(path.with_suffix(f'.{ext}'), bbox_inches='tight')
    plt.close(fig)


def main() -> None:
    """Plot the accuracies against d and write the table."""
    dataset = sys.argv[1] if len(sys.argv) > 1 else 'femnist'
    project = f'{dataset}_2agents_bottleneck'
    out = ROOT / 'results' / project
    runs = load_runs(project)
    stats = runs.groupby(['method', 'd'])[list(TITLES)].agg(
        ['mean', 'std', 'count']
    )
    ds = sorted(runs['d'].unique())

    matplotlib.use('Agg')
    use_style()
    # paper-width figure as the pilot ablation: Times text, STIX math, small markers
    plt.rcParams.update(
        {
            'text.usetex': False,
            'mathtext.fontset': 'stix',
            # Times metric-compatible fallbacks where Times New Roman is not installed
            'font.serif': [
                'Times New Roman',
                'Times',
                'Nimbus Roman',
                'TeX Gyre Termes',
                'Liberation Serif',
            ],
            'font.size': 8,
            'axes.titlesize': 8,
            'axes.labelsize': 8,
            'xtick.labelsize': 7,
            'ytick.labelsize': 7,
            'legend.fontsize': 7,
            'lines.markersize': 3,
            'lines.linewidth': 1.2,
            'savefig.dpi': 300,
            'axes.grid': False,
        }
    )
    out.mkdir(parents=True, exist_ok=True)
    for name, keys in FIGURES.items():
        plot(stats, ds, keys, out / name)

    lines = [
        '| method | d | ' + ' | '.join(col for _, col in TITLES.values()) + ' | seeds |',
        '|' + '---|' * (len(TITLES) + 3),
    ]
    order = {m: i for i, m in enumerate(METHODS)}
    rows = sorted(stats.iterrows(), key=lambda kv: (order[kv[0][0]], kv[0][1]))
    for (method, d), row in rows:
        cells = [
            f'{row[(k, "mean")]:.1f} ± {row[(k, "std")]:.1f}' for k in TITLES
        ]
        lines.append(
            f'| {METHODS[method][0]} | {d}/{d // 2} | {" | ".join(cells)} | {int(row[("comm", "count")])} |'
        )
    (out / 'bottleneck.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print(f'wrote {out}/{{{",".join(FIGURES)}}}.{{pdf,png}} and bottleneck.md')


if __name__ == '__main__':
    main()
