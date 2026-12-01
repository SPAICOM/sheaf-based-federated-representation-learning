r"""Unseen-class structure of the 4-agent shift studies, probed offline from final checkpoints.

Each agent trains on a subset of the classes (MNIST: 7 of 10 digits; FashionMNIST: 6 of 10) but its
test split holds all of them. For noncoop vs DiSheafFRL (3 seeds each) we probe, without retraining
and without wandb:

  --part within  per agent, on its own test latents, scopes unseen / seen: few-label k-NN
                 (n = 1/5/10 references per class), k-means NMI / purity, linear probe.
                 Floors: an `untrained` net (noncoop architecture + seed, no checkpoint) and `pixels`.
  --part cross   every ordered pair i -> j: i's test latents mapped into j's space by send_message
                 (noncoop: post-hoc maps refitted on the pilots; DiSheafFRL: the saved maps),
                 searched against j's own test latents. Label p@1 / p@10 per query-class scope,
                 `native` reference (j encodes the same images itself), instance top-1 / top-10,
                 and `decoded_acc` (classifier head on the mapped latents; sanity check against the
                 logged communication accuracy; `private` rows = each agent's own head).

Writes results/<study>/unseen/{within,cross}.csv (offline re-scoring caches; the tables and
figures come from scripts/plot_unseen_probes.py). The two parts are independent:
  CUDA_VISIBLE_DEVICES=0 uv run python scripts/unseen_probes.py --study mnist --part cross
  CUDA_VISIBLE_DEVICES=1 uv run python scripts/unseen_probes.py --study mnist --part within
"""

import argparse
import csv
import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ['WANDB_MODE'] = 'disabled'
import numpy as np
import torch
from hydra import compose, initialize_config_dir
from torchvision.transforms import ToTensor

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from multi_agent_experiment import (  # noqa: E402
    _build_agents,
    _build_orchestrator,
    _parse_per_agent_cfg,
)
from posthoc_on_sheaf_encoders import _setup  # noqa: E402

from src.utils.unseen_probes import (  # noqa: E402
    instance_retrieval,
    label_retrieval,
    unit,
    within_probes,
)

NONCOOP, DISHEAF = 'non_cooperative', 'di_sheaf_frl'
# final-epoch checkpoints under logs/<config>/<run id>/checkpoints (LEDGER rows
# mnist_4agents_shift_seen_unseen_rescore / fashionmnist_4agents_shift)
STUDIES = {
    'mnist': {
        'config': 'mnist_4agents_shift',
        'overrides': [
            'dataset.batch_size=256',
            'dataset.pilot_num_samples=4096',
        ],
        'lmb': '.01',
        'epoch': 99,
        'runs': {
            (NONCOOP, 42): 'c8ix7vn9',
            (NONCOOP, 43): 'x9u62pd7',
            (NONCOOP, 44): 'dsnopa19',
            (DISHEAF, 42): 'cndm7lcm',
            (DISHEAF, 43): '7x9j9uyl',
            (DISHEAF, 44): '7zvxszuc',
        },
    },
    'fashion': {
        'config': 'fashionmnist_4agents_shift',
        'overrides': [],
        'lmb': '0.1',
        'epoch': 39,
        'runs': {
            (NONCOOP, 42): 'sdgzql7q',
            (NONCOOP, 43): 'g2ff66vb',
            (NONCOOP, 44): 'm5gbsehy',
            (DISHEAF, 42): 'elaalpwu',
            (DISHEAF, 43): 'aulug7vx',
            (DISHEAF, 44): 'qa3ge59b',
        },
    },
}
OUT_DIR = {
    'mnist': ROOT / 'results/mnist_4agents_shift/unseen',
    'fashion': ROOT / 'results/fashionmnist_4agents_shift/unseen',
}
TT = ToTensor()
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
N_CLASSES = 10


@torch.no_grad()
def encode(agent, ds, bs=500):
    """Latents, labels and flattened pixels of a test split."""
    Z, Y, X = [], [], []
    for s in range(0, len(ds), bs):
        items = [ds[k] for k in range(s, min(s + bs, len(ds)))]
        x = torch.stack(
            [it[0] if torch.is_tensor(it[0]) else TT(it[0]) for it in items]
        )
        Z.append(agent.encode(x.to(DEV)).float().cpu())
        X.append(x.flatten(1))
        Y.append(torch.as_tensor([int(it[1]) for it in items]))
    return torch.cat(Z).numpy(), torch.cat(Y).numpy(), torch.cat(X).numpy()


def build(study, method, seed, load):
    """Orchestrator of one run, checkpoint loaded unless ``load`` is False (untrained control)."""
    st = STUDIES[study]
    overrides = [
        f'seed={seed}',
        f'orchestrator={method}',
        f'study_name={method}',
        *st['overrides'],
        'orchestrator.max_lmb=' + ('0' if method == NONCOOP else st['lmb']),
    ]
    with initialize_config_dir(
        config_dir=str(ROOT / 'config/hydra'), version_base=None
    ):
        cfg = compose(config_name=st['config'], overrides=overrides)
    dm, neighbors = _setup(cfg)
    pa = _parse_per_agent_cfg(cfg)
    agents, dims = _build_agents(cfg, dm, pa)
    orch = _build_orchestrator(cfg, agents, neighbors, dims, pa)
    if load:
        ckpt_dir = (
            ROOT
            / 'logs'
            / cfg.logger.project
            / st['runs'][(method, seed)]
            / 'checkpoints'
        )
        ck = next(ckpt_dir.glob(f'epoch={st["epoch"]}-*.ckpt'))
        orch.load_state_dict(
            torch.load(ck, map_location='cpu', weights_only=False)[
                'state_dict'
            ],
            strict=True,
        )
    orch.to(DEV).eval()
    orch._trainer = SimpleNamespace(datamodule=dm)
    return cfg, dm, orch


def cross_rows(tag, seed, Zs, ys, seen, orch):
    """Rows (method, seed, sender, receiver, variant, metric, scope, n, value) of every ordered pair."""
    rows = []
    n_agents = len(Zs)
    for i in range(n_agents):
        for j in range(n_agents):
            if i == j:
                continue
            aligned = len(ys[i]) == len(ys[j]) and bool((ys[i] == ys[j]).all())
            mapped = orch.send_message(
                i, j, torch.from_numpy(Zs[i]).to(DEV)
            ).float()
            dec = orch.agents[str(j)].decoder(mapped).argmax(1).cpu().numpy()
            rows.append(
                (
                    tag,
                    seed,
                    i,
                    j,
                    'mapped',
                    'decoded_acc',
                    'all',
                    len(dec),
                    float((dec == ys[i]).mean()),
                )
            )
            q, g = unit(mapped.cpu().numpy()), unit(Zs[j])
            variants = {'mapped': q} | (
                {'native': g} if aligned else {}
            )  # native: j's own encodings
            for var, qq in variants.items():
                for metric, sc, n, v in label_retrieval(
                    qq,
                    g,
                    ys[i],
                    ys[j],
                    seen[i],
                    seen[j],
                    N_CLASSES,
                    aligned,
                    DEV,
                ):
                    rows.append((tag, seed, i, j, var, metric, sc, n, v))
            if aligned:
                for metric, sc, n, v in instance_retrieval(
                    q, g, ys[i], seen[i], seen[j], N_CLASSES, DEV
                ):
                    rows.append((tag, seed, i, j, 'mapped', metric, sc, n, v))
            print(
                'cross',
                tag,
                seed,
                i,
                j,
                'aligned' if aligned else 'NOT aligned',
                flush=True,
            )
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--study', choices=list(STUDIES), required=True)
    ap.add_argument('--part', choices=['cross', 'within'], required=True)
    args = ap.parse_args()
    study, part = args.study, args.part
    out = OUT_DIR[study]
    out.mkdir(parents=True, exist_ok=True)
    within, cross = [], []
    pixels_done = False
    for (method, seed), rid in STUDIES[study]['runs'].items():
        for tag, load in ((method, True), ('untrained', False)):
            if tag == 'untrained' and (method == DISHEAF or part == 'cross'):
                continue  # same seed and architecture as noncoop: identical control
            cfg, dm, orch = build(study, method, seed, load)
            seen = {
                i: set(map(int, cfg.dataset.groups[i].target_classes))
                for i in range(cfg.dataset.n_agents)
            }
            Zs, ys = {}, {}
            for i in range(cfg.dataset.n_agents):
                Zs[i], ys[i], X = encode(
                    orch.agents[str(i)], dm.test_datasets[i]
                )
                if part == 'cross':
                    with torch.no_grad():
                        pr = (
                            orch.agents[str(i)]
                            .decoder(torch.from_numpy(Zs[i]).to(DEV))
                            .argmax(1)
                            .cpu()
                            .numpy()
                        )
                    cross.append(
                        (
                            tag,
                            seed,
                            i,
                            i,
                            'private',
                            'decoded_acc',
                            'all',
                            len(pr),
                            float((pr == ys[i]).mean()),
                        )
                    )
                    continue
                m_seen = np.isin(ys[i], sorted(seen[i]))
                for name, Z in [(tag, Zs[i])] + (
                    [] if pixels_done else [('pixels', X)]
                ):
                    for scope, m in (('unseen', ~m_seen), ('seen', m_seen)):
                        for probe, setting, v in within_probes(
                            Z[m], ys[i][m], DEV
                        ):
                            within.append(
                                (name, seed, rid, i, scope, probe, setting, v)
                            )
                        print('within', name, seed, i, scope, flush=True)
            pixels_done = True
            if part == 'cross' and tag != 'untrained':
                if method == NONCOOP and not orch._fit_alignment_maps(dm):
                    raise RuntimeError('post-hoc maps not fitted')
                with torch.no_grad():
                    cross += cross_rows(tag, seed, Zs, ys, seen, orch)
    name, header, rows = (
        (
            'within.csv',
            [
                'method',
                'seed',
                'run',
                'agent',
                'scope',
                'probe',
                'setting',
                'value',
            ],
            within,
        )
        if part == 'within'
        else (
            'cross.csv',
            [
                'method',
                'seed',
                'sender',
                'receiver',
                'variant',
                'metric',
                'scope',
                'n',
                'value',
            ],
            cross,
        )
    )
    with (out / name).open('w') as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    print('wrote', out / name)


if __name__ == '__main__':
    main()
