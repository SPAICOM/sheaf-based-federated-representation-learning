"""Local store of runs, checkpoints and scores: what every table and figure script reads.

Training writes the model, inference writes the numbers:

    checkpoints/<experiment>/<group>/[<variant>_]seed<N>_<run_id>/
        epoch=..-step=...ckpt   final model
        run.json                config and logged metrics of the run
    results/<experiment>/
        runs/<run_id>.parquet     registry: config and metrics logged in training
        scores/<run_id>.parquet   metrics recomputed from the checkpoint
        tables/  figures/         rebuilt from the two above

``<experiment>`` is the Hydra experiment config (``logger.project``), ``<group>``
the ``study_name``. One file per run, so ``results/`` (small) and
``checkpoints/`` (large) of several machines merge with a plain ``scp -r``.

``Api`` mimics the part of ``wandb.Api`` the analysis scripts use, over the
registry, so none of them needs the network.
"""

import json
import math
import os
import shutil
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
CHECKPOINTS = ROOT / 'checkpoints'
RESULTS = ROOT / 'results'
VARIANT_KEYS = ('variant',)


def _write_parquet(row: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    pd.DataFrame([row]).to_parquet(tmp, index=False)
    os.replace(tmp, path)


def _plain(value):
    """JSON-safe copy (tensors and numpy scalars become numbers)."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_plain(v) for v in value]
    if hasattr(value, 'item'):
        return value.item()
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


def run_dir(experiment: str, group: str, seed, run_id: str, variant: str = '') -> Path:
    """Folder of a run's checkpoint."""
    name = (f'{variant}_' if variant else '') + f'seed{seed}_{run_id}'
    return CHECKPOINTS / experiment / group / name


def checkpoint_dir(experiment: str, run_id: str) -> Path:
    """Folder holding the run's checkpoint; a non-existing path when it is not here."""
    found = sorted((CHECKPOINTS / experiment).glob(f'*/*seed*_{run_id}'))
    return found[0] if found else CHECKPOINTS / experiment / '_missing' / run_id


def checkpoint(experiment: str, run_id: str) -> Path | None:
    """Final checkpoint of a run, or None."""
    found = sorted(checkpoint_dir(experiment, run_id).glob('*.ckpt'))
    return found[-1] if found else None


def write_run(
    experiment: str,
    run_id: str,
    *,
    group: str,
    config: dict,
    summary: dict,
    state: str = 'finished',
    created_at: str | None = None,
    source: str = 'train',
) -> dict:
    """Register a run (``results/<experiment>/runs/<run_id>.parquet``)."""
    record = {
        'run_id': run_id,
        'experiment': experiment,
        'group': group,
        'seed': config.get('seed'),
        'state': state,
        'created_at': created_at or datetime.now(UTC).strftime('%Y-%m-%dT%H:%M:%SZ'),
        'source': source,
        'config_json': json.dumps(_plain(config)),
        'summary_json': json.dumps(_plain(summary)),
    }
    _write_parquet(record, RESULTS / experiment / 'runs' / f'{run_id}.parquet')
    ckpt_dir = checkpoint_dir(experiment, run_id)
    if ckpt_dir.exists():
        (ckpt_dir / 'run.json').write_text(json.dumps(record, indent=1))
    return record


def export_run(
    experiment: str,
    run_id: str,
    *,
    group: str,
    config: dict,
    summary: dict,
    checkpoint_path: str | Path | None,
    variant: str = '',
) -> None:
    """End of training: move the final checkpoint into the store and register the run."""
    if checkpoint_path and Path(checkpoint_path).is_file():
        target = run_dir(experiment, group, config.get('seed'), run_id, variant)
        target.mkdir(parents=True, exist_ok=True)
        shutil.move(str(checkpoint_path), target / Path(checkpoint_path).name)
    write_run(experiment, run_id, group=group, config=config, summary=summary)


class Run:
    """One registered run, shaped like a ``wandb`` run."""

    def __init__(self, record: dict):
        self.record = dict(record)
        self.id = record['run_id']
        self.experiment = record['experiment']
        self.group = record['group']
        self.state = record['state']
        self.created_at = record['created_at']
        self.heartbeatAt = record['created_at']
        self.config = json.loads(record['config_json'])
        self.summary = {
            k: v
            for k, v in json.loads(record['summary_json']).items()
            if not (isinstance(v, float) and math.isnan(v))
        }
        self.path = ['local', self.experiment, self.id]
        self.name = self.id
        self.metadata = {}

    def update(self) -> None:
        """Persist a changed ``group`` (the lambda selection of tune_and_run)."""
        write_run(
            self.experiment,
            self.id,
            group=self.group,
            config=self.config,
            summary=self.summary,
            state=self.state,
            created_at=self.created_at,
            source=self.record['source'],
        )


def runs(experiment: str) -> list[Run]:
    """Every registered run of an experiment, oldest first."""
    records = {}
    for f in (CHECKPOINTS / experiment).glob('*/*/run.json'):  # checkpoints copied alone
        r = json.loads(f.read_text())
        records[r['run_id']] = r
    for f in (RESULTS / experiment / 'runs').glob('*.parquet'):
        r = pd.read_parquet(f).iloc[0].to_dict()
        records[r['run_id']] = r
    return sorted((Run(r) for r in records.values()), key=lambda r: (r.created_at, r.id))


class Api:
    """The subset of ``wandb.Api`` the scripts use, over the local registry."""

    default_entity = 'local'

    def runs(self, path: str, filters: dict | None = None) -> list[Run]:
        """Runs of ``<anything>/<experiment>``, optionally filtered by group / state."""
        found = runs(str(path).split('/')[-1])
        for key, value in (filters or {}).items():
            found = [r for r in found if getattr(r, key) == value]
        return found

    def run(self, path: str) -> Run:
        """One run by ``<anything>/<experiment>/<run_id>``."""
        experiment, run_id = str(path).split('/')[-2:]
        for r in runs(experiment):
            if r.id == run_id:
                return r
        raise LookupError(f'run {run_id} of {experiment} is not in the local store')

    def projects(self, entity: str | None = None) -> list:
        """Experiments with at least one registered run."""
        names = {p.parent.parent.name for p in RESULTS.glob('*/runs/*.parquet')}
        return [SimpleNamespace(name=n) for n in sorted(names)]

    def flush(self) -> None:
        """Nothing is cached."""


def score_path(experiment: str, run_id: str) -> Path:
    """Parquet of one run's recomputed metrics."""
    return RESULTS / experiment / 'scores' / f'{run_id}.parquet'


def load_score(experiment: str, run_id: str) -> dict | None:
    """Metrics of one scored run, or None."""
    path = score_path(experiment, run_id)
    if not path.exists():
        return None
    row = pd.read_parquet(path).iloc[0].to_dict()
    return {k: v for k, v in row.items() if k not in ('run_id', 'group', 'seed')}


def save_score(experiment: str, run: Run, metrics: dict) -> None:
    """Write one run's recomputed metrics."""
    row = {'run_id': run.id, 'group': run.group, 'seed': run.config.get('seed'), **metrics}
    _write_parquet(row, score_path(experiment, run.id))


def load_scores(experiment: str) -> pd.DataFrame:
    """One row per scored run, group and seed taken from the registry."""
    registry = {r.id: r for r in runs(experiment)}
    rows = []
    for f in sorted((RESULTS / experiment / 'scores').glob('*.parquet')):
        row = pd.read_parquet(f).iloc[0].to_dict()
        run = registry.get(row['run_id'])
        if run is not None:
            row.update(group=run.group, seed=run.config.get('seed'), created_at=run.created_at)
        rows.append(row)
    return pd.DataFrame(rows)
