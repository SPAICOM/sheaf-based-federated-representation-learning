"""Cross-domain knowledge passing: can an agent classify a domain it never trained on?

Reads results/<project>/domain_scope.parquet (scripts/domain_scope.py). For a receiver r and a
domain d that is NOT r's own, the domain-d expert is the agent trained on d. Two ways r can
classify domain-d images:

    alone    r's own encoder + decoder (what a non-cooperative agent can do)
    via d    the expert's latents of the images, mapped to r's space, decoded by r

Output (results/domainnet_6agents_figures/knowledge_pass.{pdf,png}), one row per setup:
    left    mean over receivers, per unseen domain: alone vs via-expert, NC and DiSheafFRL
    right   DiSheafFRL minus NC of the via-expert accuracy, expert (row) x receiver (column),
            paired by seed; bold when the sign is the same in every seed

    uv run python scripts/plot_knowledge_pass.py domainnet_6agents domainnet_6agents_shift \
        --names "No label shift" "Label shift (7/10 classes)" --lam 0.1
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
NC = 'NonCooperativeLearning'
GREY, BLUE, LGREY, LBLUE = '#8a8a85', '#2a74d5', '#c9c9c4', '#9bbfee'


def load(project: str, lam: float) -> pd.DataFrame:
    """Per run, receiver, expert domain: accuracy alone and via the expert (seed-paired later)."""
    d = pd.read_parquet(ROOT / 'results' / project / 'domain_scope.parquet')
    d = d[d.method.isin([NC, f'DiSheafFRL λ={lam:g}'])]
    d = d[d.test_domain != d.receiver_domain]
    key = ['run_id', 'method', 'seed', 'receiver_domain', 'test_domain']
    alone = d[d.kind == 'private'].rename(columns={'acc': 'alone'})[key + ['alone']]
    via = d[(d.kind == 'comm') & (d.sender_domain == d.test_domain)]
    via = via.rename(columns={'acc': 'via'})[key + ['via']]
    m = via.merge(alone, on=key)
    m['method'] = np.where(m.method == NC, 'NC', 'DI')
    return m


def panel_bars(ax, m: pd.DataFrame, doms: list[str]) -> None:
    g = m.groupby(['method', 'test_domain', 'seed'])[['alone', 'via']].mean().reset_index()
    x = np.arange(len(doms))
    w = 0.2
    specs = [('NC', 'alone', LGREY, 'NC alone'), ('NC', 'via', GREY, 'NC via expert'),
             ('DI', 'alone', LBLUE, 'DiSheafFRL alone'), ('DI', 'via', BLUE, 'DiSheafFRL via expert')]
    for k, (meth, col, c, lab) in enumerate(specs):
        s = g[g.method == meth].groupby('test_domain')[col].agg(['mean', 'std']).reindex(doms)
        ax.bar(x + (k - 1.5) * w, s['mean'], w, yerr=s['std'], color=c, label=lab,
               error_kw={'lw': 0.8, 'capsize': 1.5, 'color': '#444'})
    ax.set_xticks(x, doms, fontsize=8)
    ax.set_ylabel('accuracy on the unseen domain (%)', fontsize=8)
    ax.tick_params(labelsize=8)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)


def panel_matrix(ax, m: pd.DataFrame, doms: list[str], norm) -> object:
    p = m.pivot_table(index=['seed', 'test_domain', 'receiver_domain'], columns='method', values='via')
    dlt = (p['DI'] - p['NC']).rename('d').reset_index()
    mean = dlt.pivot_table(index='test_domain', columns='receiver_domain', values='d', aggfunc='mean')
    cons = dlt.pivot_table(index='test_domain', columns='receiver_domain', values='d',
                           aggfunc=lambda v: bool((v > 0).all() or (v < 0).all()))
    mean, cons = mean.reindex(index=doms, columns=doms), cons.reindex(index=doms, columns=doms)
    im = ax.imshow(mean.values, cmap='RdBu', norm=norm)
    for i in range(len(doms)):
        for j in range(len(doms)):
            v = mean.values[i, j]
            if np.isnan(v):
                ax.add_patch(plt.Rectangle((j - .5, i - .5), 1, 1, fc='#f2f2ef', ec='white'))
                continue
            ax.text(j, i, f'{v:+.1f}', ha='center', va='center', fontsize=8,
                    color='white' if abs(v) > 14 else 'black',
                    fontweight='bold' if cons.values[i, j] else 'normal', alpha=1 if cons.values[i, j] else .55)
    ax.set_xticks(range(len(doms)), doms, rotation=35, ha='right', fontsize=8)
    ax.set_yticks(range(len(doms)), doms, fontsize=8)
    ax.set_xlabel('receiver (decoder)', fontsize=8)
    ax.set_ylabel('expert of the test domain (encoder)', fontsize=8)
    for sp in ax.spines.values():
        sp.set_visible(False)
    return im


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('projects', nargs='+')
    ap.add_argument('--names', nargs='+')
    ap.add_argument('--lam', type=float, default=0.1)
    ap.add_argument('--out', default='results/domainnet_6agents_figures')
    a = ap.parse_args()
    names = a.names or a.projects
    data = [load(p, a.lam) for p in a.projects]
    doms = ['real', 'painting', 'sketch', 'quickdraw', 'clipart', 'infograph']
    norm = matplotlib.colors.TwoSlopeNorm(0, -25, 25)
    fig, axes = plt.subplots(len(data), 2, figsize=(11.5, 4.2 * len(data)),
                             gridspec_kw={'width_ratios': [1.25, 1]}, squeeze=False)
    for r, (m, name) in enumerate(zip(data, names)):
        panel_bars(axes[r, 0], m, doms)
        im = panel_matrix(axes[r, 1], m, doms, norm)
        axes[r, 0].set_title(f'{name}: classifying a domain the receiver never saw', fontsize=9, loc='left')
        axes[r, 1].set_title(f'DiSheafFRL λ={a.lam:g} − NC, via the expert', fontsize=9, loc='left')
        s = m.groupby(['method', 'seed'])[['alone', 'via']].mean().groupby('method').mean()
        print(name, '\n', s.round(1))
    axes[0, 0].legend(fontsize=7, frameon=False, ncol=2, loc='upper right')
    fig.subplots_adjust(hspace=0.55, wspace=0.3)
    fig.colorbar(im, ax=axes[:, 1], shrink=0.6, label='change vs NC (accuracy points)')
    fig.text(0.01, 0.005, 'Mean over receivers (left) and seeds ± std; right: paired by seed, bold = same sign '
             'in every seed.', fontsize=7, color='#777')
    out = ROOT / a.out
    for ext in ('pdf', 'png'):
        fig.savefig(out / f'knowledge_pass.{ext}', dpi=200, bbox_inches='tight')


if __name__ == '__main__':
    main()
