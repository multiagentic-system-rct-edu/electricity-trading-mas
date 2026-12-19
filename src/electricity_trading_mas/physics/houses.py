"""House population: types by share and per-house parameters."""

from dataclasses import dataclass

import numpy as np

from electricity_trading_mas.config import (
    BatteryConfig,
    HouseParams,
    HousesConfig,
    LoadConfig,
    PVConfig,
    sample,
)
from electricity_trading_mas.physics.battery import BatteryParams


@dataclass(frozen=True)
class PVParams:
    """PV system of one house; azimuth 180 is south."""

    kwp: float
    tilt: float
    azimuth: float
    gamma_pdc: float
    system_losses: float
    inverter_efficiency: float


@dataclass(frozen=True)
class HouseSpec:
    """Fixed parameters of one house for a run."""

    id: int
    type: str
    load: LoadConfig
    annual_kwh: float
    pv: PVParams | None
    battery: BatteryParams | None
    soc_initial_kwh: float
    battery_rule: str


def largest_remainder(shares: list[float], count: int) -> list[int]:
    """Split ``count`` by ``shares``; leftovers go to the largest fractions first."""
    quotas = [s * count for s in shares]
    counts = [int(q) for q in quotas]
    order = sorted(range(len(shares)), key=lambda i: (counts[i] - quotas[i], i))
    for i in order[: count - sum(counts)]:
        counts[i] += 1
    return counts


def _pv(cfg: PVConfig, rng: np.random.Generator) -> PVParams:
    return PVParams(
        sample(cfg.kwp, rng),
        sample(cfg.tilt, rng),
        sample(cfg.azimuth, rng),
        cfg.gamma_pdc,
        cfg.system_losses,
        cfg.inverter_efficiency,
    )


def _battery(cfg: BatteryConfig, rng: np.random.Generator) -> BatteryParams:
    return BatteryParams(
        sample(cfg.capacity_kwh, rng),
        sample(cfg.power_kw, rng),
        cfg.charge_efficiency,
        cfg.discharge_efficiency,
        cfg.soc_min,
        cfg.soc_max,
        cfg.self_discharge_per_hour,
    )


def _spec(hid: int, p: HouseParams, rng: np.random.Generator) -> HouseSpec:
    battery = _battery(p.battery, rng) if p.battery else None
    return HouseSpec(
        id=hid,
        type=p.type,
        load=p.load,
        annual_kwh=sample(p.load.annual_kwh, rng),
        pv=_pv(p.pv, rng) if p.pv else None,
        battery=battery,
        soc_initial_kwh=p.battery.soc_initial * battery.capacity_kwh
        if p.battery and battery
        else 0.0,
        battery_rule=p.battery.rule if p.battery else "idle",
    )


def build_house_specs(cfg: HousesConfig, rng: np.random.Generator) -> list[HouseSpec]:
    """Build specs for houses ``0..count-1``; explicit entries replace generated."""
    counts = largest_remainder([t.share for t in cfg.types], cfg.count)
    ordered = [t for t, n in zip(cfg.types, counts, strict=True) for _ in range(n)]
    params: list[HouseParams] = [ordered[i] for i in rng.permutation(len(ordered))]
    for e in cfg.explicit:
        params[e.id] = e
    return [_spec(i, p, rng) for i, p in enumerate(params)]
