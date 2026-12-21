"""Sweeps: run a grid of configs over seeds and collect metrics as CSV."""

import itertools
import json
import time
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from pydantic import BaseModel, ConfigDict

from electricity_trading_mas.analytics.metrics import (
    house_metrics,
    learning_curve,
    run_metrics,
)
from electricity_trading_mas.config import SimConfig, load_config
from electricity_trading_mas.simulation.model import EnergyMarketModel
from electricity_trading_mas.simulation.training import pretrain

GRID_ONLY = [
    "market.mechanism=grid_only",
    "market.day_ahead.enabled=false",
    "strategies=[{name: passive, share: 1.0}]",
    "run.train_days=0",
]


class Sweep(BaseModel):
    """A sweep file: base config, common overrides, grid axes and seeds.

    An axis is a list of values or a mapping ``label: value``. Every config
    is compared with ``baseline`` (overrides on top of it) on the same seed.
    """

    model_config = ConfigDict(extra="forbid")

    name: str
    config: Path | None = None
    seeds: list[int] = list(range(10))
    set: list[str] = []
    grid: dict[str, list[Any] | dict[str, Any]] = {}
    baseline: list[str] = GRID_ONLY
    keep_logs: bool = False


@dataclass(frozen=True)
class Task:
    """One run of the sweep."""

    labels: dict[str, str]
    overrides: tuple[str, ...]
    seed: int

    @property
    def run_id(self) -> str:
        """Folder-safe id from the labels and seed."""
        parts = [v.replace("/", "_").replace(" ", "") for v in self.labels.values()]
        return "-".join([*parts, f"seed{self.seed}"])


def expand(sweep: Sweep) -> list[Task]:
    """Every combination of the grid axes, for every seed."""
    axes = []
    for key, values in sweep.grid.items():
        pairs = values.items() if isinstance(values, dict) else [(v, v) for v in values]
        axes.append([(key, str(label), f"{key}={v}") for label, v in pairs])
    tasks: list[Task] = []
    for combo in itertools.product(*axes):
        labels = {k: label for k, label, _ in combo}
        overrides = (*sweep.set, *(o for _, _, o in combo))
        tasks.extend(Task(labels, overrides, s) for s in sweep.seeds)
    return tasks


def _config(
    sweep: Sweep, overrides: Sequence[str], seed: int, run_id: str
) -> SimConfig:
    return load_config(
        sweep.config, [*overrides, f"run.seed={seed}", f"output.run_id={run_id}"]
    )


def _key(cfg: SimConfig) -> str:
    d = cfg.model_dump(mode="json")
    d.pop("output")
    return json.dumps(d, sort_keys=True)


def _baseline(cfg: SimConfig) -> pd.DataFrame:
    h = EnergyMarketModel(cfg).run().frames()["houses"]
    return h[["house_id", "paid", "received"]]


def _run(
    cfg: SimConfig, base: pd.DataFrame, labels: dict[str, str], logs: Path | None
) -> tuple[dict[str, Any], pd.DataFrame, pd.DataFrame | None]:
    learned, train_log = pretrain(cfg)
    model = EnergyMarketModel(cfg, learned)
    start = time.perf_counter()
    f = model.run().frames()
    seconds = time.perf_counter() - start
    if logs is not None:
        model.log.write(logs / model.log.run_id)
    meta: dict[str, Any] = {**labels, "seed": cfg.run.seed}
    b = {"houses": base}
    row = meta | run_metrics(f, cfg.run.step_minutes / 60, b)
    row |= {"steps": len(model.index), "step_seconds": seconds / len(model.index)}
    houses = house_metrics(f, b).assign(**meta)
    curve = None
    if train_log is not None:
        curve = learning_curve(train_log.frames()).assign(**meta)
    return row, houses, curve


def run_sweep(path: Path, out_root: Path, jobs: int = 1) -> Path:
    """Run a sweep file; write ``metrics``, ``houses``, ``learning`` CSVs.

    Returns ``out_root/<name>``.
    """
    sweep = Sweep.model_validate(yaml.safe_load(path.read_text()))
    out = out_root / sweep.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "sweep.yaml").write_text(path.read_text())
    tasks = expand(sweep)
    cfgs = [_config(sweep, t.overrides, t.seed, t.run_id) for t in tasks]
    base_cfgs = [
        _config(sweep, [*t.overrides, *sweep.baseline], t.seed, f"baseline-{t.seed}")
        for t in tasks
    ]
    unique = {_key(c): c for c in base_cfgs}
    logs = out / "runs" if sweep.keep_logs else None
    with ProcessPoolExecutor(jobs) if jobs > 1 else _Serial() as pool:
        bases = dict(zip(unique, pool.map(_baseline, unique.values()), strict=True))
        results = list(
            pool.map(
                _run,
                cfgs,
                [bases[_key(c)] for c in base_cfgs],
                [t.labels for t in tasks],
                [logs] * len(tasks),
            )
        )
    pd.DataFrame([r for r, _, _ in results]).to_csv(out / "metrics.csv", index=False)
    pd.concat([h for _, h, _ in results]).to_csv(out / "houses.csv", index=False)
    curves = [c for _, _, c in results if c is not None]
    if curves:
        pd.concat(curves).to_csv(out / "learning.csv", index=False)
    return out


class _Serial:
    """Same ``map`` as a process pool, run in this process."""

    def __enter__(self) -> "_Serial":
        return self

    def __exit__(self, *exc: object) -> None:
        pass

    def map(self, fn: Any, *its: Any) -> Any:
        return map(fn, *its)
