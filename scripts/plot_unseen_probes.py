r"""Tables and figures of the unseen-class probes (MNIST and FashionMNIST 4-agent shift studies).

Reads the offline probe caches written by scripts/unseen_probes.py (no checkpoints, no wandb):
  results/mnist_4agents_shift/unseen/{within,cross}.csv
  results/fashionmnist_4agents_shift/unseen/{within,cross}.csv
and writes, next to each study's CSVs:
  summary.md                         within-agent probes, label / instance retrieval, per-agent unseen
                                     scores, decoded-accuracy sanity check (mean +- sample SD over seeds)
  unseen_within.{pdf,png}            (a) one-shot k-NN, (b) k-means NMI, (c) linear probe; unseen vs seen
  unseen_retrieval.{pdf,png}         (a) label precision@1, (b) instance top-10, by query-class scope
and results/mnist_4agents_shift/unseen/comparison.md (both datasets side by side).

Aggregation: mean over agents (within) or sender-receiver pairs (cross) per seed, then mean and sample SD
over seeds 42/43/44. The `pixels` floor has no seed (one row set). Values are in %, NMI scaled by 100.
Usage: uv run python scripts/plot_unseen_probes.py [--results-root results]
"""

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.utils.plotting import use_style  # noqa: E402

STUDIES = {
    'mnist': 'mnist_4agents_shift',
    'fashion': 'fashionmnist_4agents_shift',
}
TITLES = {'mnist': 'MNIST', 'fashion': 'FashionMNIST'}
METHODS = ['pixels', 'untrained', 'non_cooperative', 'di_sheaf_frl']
LABELS = {
    'pixels': 'Raw pixels',
    'untrained': 'Untrained',
    'non_cooperative': 'Non-coop',
    'di_sheaf_frl': 'DiSheafFRL',
}
COLORS = {
    'pixels': 'tab:olive',
    'untrained': 'tab:gray',
    'non_cooperative': 'tab:orange',
    'di_sheaf_frl': 'tab:blue',
}
# (label, probe, setting)
PROBES = [
    ('k-NN, 1 label per class', 'fewlabel', 'n1_k1'),
    ('k-NN, 5 labels per class', 'fewlabel', 'n5_k1'),
    ('k-NN, 10 labels per class', 'fewlabel', 'n10_k1'),
    ('k-means NMI', 'kmeans', 'nmi'),
    ('k-means purity', 'kmeans', 'purity'),
    ('linear', 'linear', 'acc'),
]
SCOPES = [
    ('all', 'All'),
    ('shared', 'Shared (both trained)'),
    ('recv_unseen', 'Receiver unseen'),
    ('send_unseen', 'Sender unseen'),
    ('both_unseen', 'Both unseen'),
]


def seed_means(d: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Mean over rows per (by, seed), then mean / sample SD over seeds, in %."""
    per_seed = d.groupby([*by, 'seed']).value.mean().mul(100).reset_index()
    g = per_seed.groupby(by).value
    return pd.DataFrame(
        {'mean': g.mean(), 'sd': g.std(ddof=1), 'n': g.size()}
    ).reset_index()


def cell(t: pd.DataFrame, key: dict, sd: bool = True) -> str:
    """'mean +- sd' (or 'mean' with one seed / sd False) of the row matching ``key``."""
    m = t
    for k, v in key.items():
        m = m[m[k] == v]
    if m.empty:
        return ''
    r = m.iloc[0]
    if not sd or r.n < 2:
        return f'{r["mean"]:.1f}'
    return f'{r["mean"]:.1f} ± {r["sd"]:.1f}'


def md(rows: list[list[str]], header: list[str]) -> str:
    lines = ['| ' + ' | '.join(header) + ' |', '|' + ' --- |' * len(header)]
    lines += ['| ' + ' | '.join(r) + ' |' for r in rows]
    return '\n'.join(lines) + '\n'


def within_table(w: pd.DataFrame) -> str:
    t = seed_means(w, ['method', 'scope', 'probe', 'setting'])
    rows = []
    for scope in ('unseen', 'seen'):
        for label, probe, setting in PROBES:
            key = {'scope': scope, 'probe': probe, 'setting': setting}
            rows.append(
                [scope.capitalize(), label]
                + [cell(t, {**key, 'method': m}) for m in METHODS]
            )
    return md(rows, ['Scope', 'Probe', *(LABELS[m] for m in METHODS)])


def per_agent_table(w: pd.DataFrame) -> str:
    d = w[(w.scope == 'unseen') & w.method.isin(METHODS[2:])]
    rows = []
    for label, probe, setting in PROBES[:1] + PROBES[3:4]:
        sel = d[(d.probe == probe) & (d.setting == setting)]
        t = seed_means(sel, ['method', 'agent'])
        for m in METHODS[2:]:
            rows.append(
                [label, LABELS[m]]
                + [
                    cell(t, {'method': m, 'agent': a})
                    for a in sorted(d.agent.unique())
                ]
            )
    return md(
        rows,
        [
            'Unseen probe',
            'Method',
            *(f'agent {a}' for a in sorted(d.agent.unique())),
        ],
    )


def label_table(c: pd.DataFrame) -> str:
    d = c[(c.metric == 'label_p1') & (c.method != 'untrained')]
    t = seed_means(d, ['method', 'variant', 'scope'])
    cols = [(m, v) for m in METHODS[:1:-1] for v in ('mapped', 'native')]
    rows = [
        [name]
        + [cell(t, {'method': m, 'variant': v, 'scope': sc}) for m, v in cols]
        for sc, name in SCOPES
    ]
    header = ['Query classes'] + [f'{LABELS[m]} {v}' for m, v in cols]
    return md(rows, header)


def instance_table(c: pd.DataFrame) -> str:
    d = c[c.metric.isin(['inst_top1', 'inst_top10'])]
    t = seed_means(d, ['method', 'metric', 'scope'])
    cols = [
        (m, k) for m in METHODS[:1:-1] for k in ('inst_top1', 'inst_top10')
    ]
    rows = [
        [name]
        + [cell(t, {'method': m, 'metric': k, 'scope': sc}) for m, k in cols]
        for sc, name in SCOPES[:4]
    ]
    header = ['Query classes'] + [f'{LABELS[m]} top-{k[8:]}' for m, k in cols]
    return md(rows, header)


def decoded_table(c: pd.DataFrame) -> str:
    d = c[c.metric == 'decoded_acc']
    t = seed_means(d, ['method', 'variant'])
    rows = [
        [name, *(cell(t, {'method': m, 'variant': v}) for m in METHODS[2:])]
        for v, name in (
            ('mapped', 'Communication (mapped latents, classifier head)'),
            ('private', 'Private (own head, own latents)'),
        )
    ]
    return md(rows, ['Decoded accuracy', *(LABELS[m] for m in METHODS[2:])])


def summary(study: str, w: pd.DataFrame, c: pd.DataFrame) -> str:
    return (
        f'# Unseen-class probes, {TITLES[study]} 4-agent shift study\n\n'
        'Generated by `scripts/plot_unseen_probes.py` from `within.csv` / `cross.csv` '
        '(`scripts/unseen_probes.py`). Mean ± sample SD over seeds 42/43/44 of the per-seed mean over '
        'agents (within) or the 12 sender-receiver pairs (cross), in %; NMI x100. Raw pixels have no '
        'seed. k-NN rows use k = 1.\n\n'
        '## Within-agent probes\n\n' + within_table(w) + '\n'
        '## Unseen scope per agent (mean over seeds)\n\n'
        + per_agent_table(w)
        + '\n'
        '## Cross-agent label retrieval, precision@1\n\n'
        'Sender latents mapped into the receiver space vs the receiver encoding the same images itself '
        '(native).\n\n' + label_table(c) + '\n'
        '## Cross-agent instance retrieval (mapped only)\n\n'
        "Is the exact same image among the receiver gallery's 1 / 10 nearest neighbours?\n\n"
        + instance_table(c)
        + '\n## Decoded accuracy (sanity check against the logged test metrics)\n\n'
        + decoded_table(c)
    )


def load(root: Path, study: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = root / STUDIES[study] / 'unseen'
    return pd.read_csv(d / 'within.csv'), pd.read_csv(d / 'cross.csv')


def bars(ax, groups, series, width=0.8):
    """Grouped bars: ``series`` = [(label, color, hatch, [(mean, sd)] per group)]."""
    n = len(series)
    x = np.arange(len(groups))
    for k, (label, color, hatch, vals) in enumerate(series):
        mean = [v[0] for v in vals]
        sd = [0 if np.isnan(v[1]) else v[1] for v in vals]
        ax.bar(
            x + (k - (n - 1) / 2) * width / n,
            mean,
            width / n,
            yerr=sd,
            color=color,
            hatch=hatch,
            edgecolor='white' if not hatch else 'black',
            linewidth=0.6,
            capsize=3,
            label=label,
        )
    ax.set_xticks(x, groups)
    ax.set_ylim(0, 100)
    ax.grid(axis='y', alpha=0.3)


def val(t, key):
    m = t
    for k, v in key.items():
        m = m[m[k] == v]
    r = m.iloc[0] if len(m) else None
    return (np.nan, np.nan) if r is None else (r['mean'], r['sd'])


def figure_within(study: str, w: pd.DataFrame, out: Path) -> None:
    t = seed_means(w, ['method', 'scope', 'probe', 'setting'])
    panels = [
        ('(a) One-shot k-NN', 'fewlabel', 'n1_k1'),
        ('(b) k-means NMI', 'kmeans', 'nmi'),
        ('(c) Linear probe', 'linear', 'acc'),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(20, 6), sharey=True)
    for ax, (title, probe, setting) in zip(axes, panels):
        # one group per method: unseen (solid) next to seen (hatched)
        x = np.arange(len(METHODS))
        for k, scope in enumerate(('unseen', 'seen')):
            vals = [
                val(
                    t,
                    {
                        'method': m,
                        'scope': scope,
                        'probe': probe,
                        'setting': setting,
                    },
                )
                for m in METHODS
            ]
            ax.bar(
                x + (k - 0.5) * 0.38,
                [v[0] for v in vals],
                0.38,
                yerr=[0 if np.isnan(v[1]) else v[1] for v in vals],
                color=[COLORS[m] for m in METHODS],
                hatch='' if scope == 'unseen' else '//',
                edgecolor='white' if scope == 'unseen' else 'black',
                linewidth=0.6,
                capsize=3,
            )
        ax.set_xticks(x, [LABELS[m] for m in METHODS], rotation=20, ha='right')
        ax.set_ylim(0, 100)
        ax.grid(axis='y', alpha=0.3)
        ax.set_title(title)
    axes[0].set_ylabel('Accuracy / NMI (\\%)')
    from matplotlib.patches import Patch

    axes[2].legend(
        handles=[
            Patch(
                facecolor='lightgray',
                edgecolor='white',
                label='Unseen classes',
            ),
            Patch(
                facecolor='lightgray',
                edgecolor='black',
                hatch='//',
                label='Seen classes',
            ),
        ],
        loc='upper right',
        bbox_to_anchor=(1.0, -0.22),
        ncol=2,
    )
    fig.suptitle(f'{TITLES[study]}: within-agent probes', y=1.0)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(out / f'unseen_within.{ext}', bbox_inches='tight')
    plt.close(fig)


def figure_retrieval(study: str, c: pd.DataFrame, out: Path) -> None:
    lab = seed_means(
        c[(c.metric == 'label_p1') & (c.method != 'untrained')],
        ['method', 'variant', 'scope'],
    )
    inst = seed_means(c[c.metric == 'inst_top10'], ['method', 'scope'])
    fig, axes = plt.subplots(
        1, 2, figsize=(20, 6.5), gridspec_kw={'width_ratios': [5, 4]}
    )
    names = [n.replace(' (both trained)', '') for _, n in SCOPES]
    bars(
        axes[0],
        names,
        [
            (
                f'{LABELS[m]} {v}',
                COLORS[m],
                '' if v == 'mapped' else '//',
                [
                    val(lab, {'method': m, 'variant': v, 'scope': sc})
                    for sc, _ in SCOPES
                ],
            )
            for m in METHODS[2:]
            for v in ('mapped', 'native')
        ],
    )
    axes[0].set_title('(a) Label precision@1')
    axes[0].set_ylabel('Retrieved class correct (\\%)')
    axes[0].legend(
        loc='upper center', bbox_to_anchor=(0.5, -0.22), ncol=4, fontsize=16
    )
    bars(
        axes[1],
        names[:4],
        [
            (
                LABELS[m],
                COLORS[m],
                '',
                [
                    val(inst, {'method': m, 'scope': sc})
                    for sc, _ in SCOPES[:4]
                ],
            )
            for m in METHODS[2:]
        ],
    )
    axes[1].set_title('(b) Instance top-10 (mapped)')
    axes[1].set_ylabel('Same image in top 10 (\\%)')
    axes[1].legend(loc='upper center', bbox_to_anchor=(0.5, -0.22), ncol=2)
    for ax in axes:
        ax.tick_params(axis='x', rotation=20)
        for lab_ in ax.get_xticklabels():
            lab_.set_ha('right')
    fig.suptitle(
        f'{TITLES[study]}: cross-agent retrieval by query-class scope', y=1.0
    )
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(out / f'unseen_retrieval.{ext}', bbox_inches='tight')
    plt.close(fig)


def comparison(data: dict) -> str:
    """Both datasets side by side: the headline probes, floors, gaps and decoded accuracy."""
    t = {}
    for s, (w, c) in data.items():
        t[s] = (
            seed_means(w, ['method', 'scope', 'probe', 'setting']),
            seed_means(
                c[c.metric == 'label_p1'], ['method', 'variant', 'scope']
            ),
            seed_means(c[c.metric == 'inst_top10'], ['method', 'scope']),
            seed_means(c[c.metric == 'decoded_acc'], ['method', 'variant']),
        )

    def row(label, fn):
        return [label] + [
            fn(t[s], m) for s in ('mnist', 'fashion') for m in METHODS[2:]
        ]

    def wcell(scope, probe, setting):
        return lambda tt, m: cell(
            tt[0],
            {'method': m, 'scope': scope, 'probe': probe, 'setting': setting},
            False,
        )

    def gap(tt, m):
        u = val(
            tt[0],
            {
                'method': m,
                'scope': 'unseen',
                'probe': 'fewlabel',
                'setting': 'n1_k1',
            },
        )[0]
        s = val(
            tt[0],
            {
                'method': m,
                'scope': 'seen',
                'probe': 'fewlabel',
                'setting': 'n1_k1',
            },
        )[0]
        return f'{u - s:+.1f}'

    def floor(tt, m):
        f = [
            val(
                tt[0],
                {
                    'method': k,
                    'scope': 'unseen',
                    'probe': 'fewlabel',
                    'setting': 'n1_k1',
                },
            )[0]
            for k in ('untrained', 'pixels')
        ]
        return f'{f[0]:.1f} / {f[1]:.1f}'

    rows = [
        row(
            'Unseen k-NN, 1 label per class',
            wcell('unseen', 'fewlabel', 'n1_k1'),
        ),
        row(
            'Unseen k-NN, 10 labels per class',
            wcell('unseen', 'fewlabel', 'n10_k1'),
        ),
        row('Unseen k-means NMI', wcell('unseen', 'kmeans', 'nmi')),
        row('Floor, unseen 1-label k-NN: untrained / pixels', floor),
        row('Unseen minus seen, 1-label k-NN (pts)', gap),
        row(
            'Retrieval P@1, sender-unseen, mapped',
            lambda tt, m: cell(
                tt[1],
                {'method': m, 'variant': 'mapped', 'scope': 'send_unseen'},
                False,
            ),
        ),
        row(
            'Retrieval P@1, sender-unseen, native',
            lambda tt, m: cell(
                tt[1],
                {'method': m, 'variant': 'native', 'scope': 'send_unseen'},
                False,
            ),
        ),
        row(
            'Retrieval P@1, shared, mapped',
            lambda tt, m: cell(
                tt[1],
                {'method': m, 'variant': 'mapped', 'scope': 'shared'},
                False,
            ),
        ),
        row(
            'Instance top-10, all queries',
            lambda tt, m: cell(tt[2], {'method': m, 'scope': 'all'}, False),
        ),
        row(
            'Decoded communication accuracy',
            lambda tt, m: cell(
                tt[3], {'method': m, 'variant': 'mapped'}, False
            ),
        ),
    ]
    header = ['Measure'] + [
        f'{TITLES[s]} {LABELS[m]}'
        for s in ('mnist', 'fashion')
        for m in METHODS[2:]
    ]
    return (
        '# Unseen-class probes: MNIST vs FashionMNIST\n\n'
        'Means over seeds 42/43/44, in %. MNIST: lambda .01, 4096 pilots, 7 of 10 digits per agent. '
        'FashionMNIST: lambda .1, 2048 pilots, 6 of 10 classes per agent. Caveats: state/FINDINGS.md.\n\n'
        + md(rows, header)
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results-root', type=Path, default=ROOT / 'results')
    args = ap.parse_args()
    use_style()
    plt.rcParams.update(
        {
            'font.size': 18,
            'axes.titlesize': 20,
            'axes.labelsize': 20,
            'xtick.labelsize': 16,
            'ytick.labelsize': 18,
            'legend.fontsize': 16,
        }
    )
    data = {}
    for study in STUDIES:
        w, c = load(args.results_root, study)
        data[study] = (w, c)
        out = args.results_root / STUDIES[study] / 'unseen'
        (out / 'summary.md').write_text(summary(study, w, c))
        figure_within(study, w, out)
        figure_retrieval(study, c, out)
        print('wrote', out)
    comp = args.results_root / STUDIES['mnist'] / 'unseen' / 'comparison.md'
    comp.write_text(comparison(data))
    print('wrote', comp)


if __name__ == '__main__':
    main()
