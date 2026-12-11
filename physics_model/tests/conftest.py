import dataclasses

import pytest

from energy_sim.config.config import Config, LineLimitsConfig
from energy_sim.physics.simulation import PhysicalModel


def make_config(**kw) -> Config:
    kw.setdefault("n_steps", 48)
    return Config(**kw)


def with_limits(cfg: Config, **ll) -> Config:
    return dataclasses.replace(cfg, line_limits=dataclasses.replace(cfg.line_limits, **ll))


def residuals(model: PhysicalModel, res) -> dict[int, float]:
    """gen + imp + dis + bought - (cons + exp + chg + sold) для каждого дома."""
    out = {}
    for h in model.houses:
        i = h.id
        ch, dis = res.battery_applied[i]
        lhs = h.generation_kw + res.grid_import_kw[i] + dis + res.local_bought_kw[i]
        rhs = h.consumption_kw + res.grid_export_kw[i] + ch + res.local_sold_kw[i]
        out[i] = lhs - rhs
    return out


@pytest.fixture
def cfg() -> Config:
    return make_config()
