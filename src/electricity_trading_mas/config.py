"""Simulation config: pydantic models, YAML loading and ``--set`` overrides."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, time
from pathlib import Path
from typing import Annotated, Any, Literal, Self

import numpy as np
import yaml
from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    model_validator,
)

SHARE_TOL = 1e-9


def _check_range(v: float | tuple[float, float]) -> float | tuple[float, float]:
    if isinstance(v, tuple) and v[0] > v[1]:
        raise ValueError(f"range min > max: {v}")
    return v


def _no_int_time(v: Any) -> Any:
    if isinstance(v, int):
        raise ValueError("write times as quoted strings, e.g. '22:00'")
    return v


ValueOrRange = Annotated[float | tuple[float, float], AfterValidator(_check_range)]
"""A fixed value, or a ``[min, max]`` range sampled uniformly per house."""
Clock = Annotated[time, BeforeValidator(_no_int_time)]


def sample(v: float | tuple[float, float], rng: np.random.Generator) -> float:
    """Return ``v``, or a uniform draw from the range ``v``."""
    if isinstance(v, tuple):
        return float(rng.uniform(v[0], v[1]))
    return float(v)


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RunConfig(_Model):
    seed: int = 42
    start: date = date(2026, 6, 1)
    days: int = 7
    step_minutes: int = 15
    train_days: int = 0

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.step_minutes <= 0 or 1440 % self.step_minutes:
            raise ValueError("run.step_minutes must divide 1440")
        if self.days < 1:
            raise ValueError("run.days must be >= 1")
        if self.train_days < 0:
            raise ValueError("run.train_days must be >= 0")
        return self


class LocationConfig(_Model):
    name: str = "Warsaw"
    latitude: float = 52.23
    longitude: float = 21.01
    altitude: float = 100.0
    timezone: str = "Europe/Warsaw"


class WeatherConfig(_Model):
    mode: Literal["synthetic", "file"] = "synthetic"
    scenario: Literal["clear", "mixed", "overcast", "variable"] = "mixed"
    clearsky_model: Literal["ineichen", "haurwitz", "simplified_solis"] = "ineichen"
    clearness_mean: float | None = None
    clearness_std: float | None = None
    persistence: float | None = None
    temp_mean_c: float = 18.0
    temp_amplitude_c: float = 6.0
    wind_speed: float = 1.0
    file: Path | None = None

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.mode == "file" and self.file is None:
            raise ValueError("weather.file is required when weather.mode is 'file'")
        if self.persistence is not None and not 0 <= self.persistence < 1:
            raise ValueError("weather.persistence must be in [0, 1)")
        return self


class PVConfig(_Model):
    kwp: ValueOrRange = (3.0, 8.0)
    tilt: ValueOrRange = (25.0, 40.0)
    azimuth: ValueOrRange = (150.0, 210.0)
    gamma_pdc: float = -0.004
    system_losses: float = 0.14
    inverter_efficiency: float = 0.96


class BatteryConfig(_Model):
    capacity_kwh: ValueOrRange = (5.0, 13.5)
    power_kw: ValueOrRange = (2.5, 5.0)
    charge_efficiency: float = 0.95
    discharge_efficiency: float = 0.95
    soc_min: float = 0.1
    soc_max: float = 1.0
    soc_initial: float = 0.5
    self_discharge_per_hour: float = 0.0005
    rule: Literal["self_consumption", "idle"] = "self_consumption"

    @model_validator(mode="after")
    def _check(self) -> Self:
        if not 0 <= self.soc_min <= self.soc_initial <= self.soc_max <= 1:
            raise ValueError("need 0 <= soc_min <= soc_initial <= soc_max <= 1")
        if not (0 < self.charge_efficiency <= 1 and 0 < self.discharge_efficiency <= 1):
            raise ValueError("battery efficiencies must be in (0, 1]")
        if not 0 <= self.self_discharge_per_hour < 1:
            raise ValueError("battery.self_discharge_per_hour must be in [0, 1)")
        return self


class LoadConfig(_Model):
    profile: Literal["h25", "g25", "l25"] = "h25"
    annual_kwh: ValueOrRange = (2500.0, 5000.0)
    noise_std: float = 0.1
    holidays: list[date] = []
    file: Path | None = None


HouseType = Literal["consumer", "pv", "pv_battery"]


class HouseParams(_Model):
    type: HouseType
    load: LoadConfig = LoadConfig()
    pv: PVConfig | None = None
    battery: BatteryConfig | None = None

    @model_validator(mode="after")
    def _check_parts(self) -> Self:
        if (self.pv is not None) != (self.type != "consumer"):
            raise ValueError(f"type {self.type!r}: pv must be set only for pv types")
        if (self.battery is not None) != (self.type == "pv_battery"):
            raise ValueError(
                f"type {self.type!r}: battery must be set only for pv_battery"
            )
        return self


class HouseTypeConfig(HouseParams):
    share: float


class ExplicitHouse(HouseParams):
    id: int


def _default_types() -> list[HouseTypeConfig]:
    return [
        HouseTypeConfig(type="consumer", share=0.4),
        HouseTypeConfig(type="pv", share=0.3, pv=PVConfig()),
        HouseTypeConfig(
            type="pv_battery", share=0.3, pv=PVConfig(), battery=BatteryConfig()
        ),
    ]


class HousesConfig(_Model):
    count: int = 20
    types: list[HouseTypeConfig] = _default_types()
    explicit: list[ExplicitHouse] = []

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.count < 1:
            raise ValueError("houses.count must be >= 1")
        total = sum(t.share for t in self.types)
        if abs(total - 1) > SHARE_TOL or any(t.share < 0 for t in self.types):
            raise ValueError(
                f"houses.types shares must be >= 0 and sum to 1, got {total}"
            )
        bad = [h.id for h in self.explicit if not 0 <= h.id < self.count]
        if bad:
            raise ValueError(f"houses.explicit ids out of range: {bad}")
        return self


class TariffPeriod(_Model):
    start: Clock
    end: Clock
    retail: float
    feed_in: float
    days: Literal["all", "weekday", "weekend"] = "all"


def _default_periods() -> list[TariffPeriod]:
    return [
        TariffPeriod(start=time(7), end=time(22), retail=0.30, feed_in=0.08),
        TariffPeriod(start=time(22), end=time(7), retail=0.20, feed_in=0.08),
    ]


class TariffConfig(_Model):
    periods: list[TariffPeriod] = _default_periods()
    file: Path | None = None


class EdgeConfig(_Model):
    parent: str
    child: str
    capacity_kw: float | None = None


class NetworkConfig(_Model):
    topology: Literal["generated", "explicit"] = "generated"
    branches: int = 2
    houses_per_bus: int = 2
    line_capacity_kw: float = 30.0
    transformer_capacity_kw: float = 100.0
    connection_capacity_kw: float | None = None
    edges: list[EdgeConfig] = []
    house_buses: dict[int, str] = {}
    physical_curtailment: bool = True
    trade_limits: bool = True
    trade_capacity_factor: float = 1.0
    trade_limit_mode: Literal["shrink", "reject"] = "shrink"

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.topology == "explicit" and not self.edges:
            raise ValueError("network.edges is required for explicit topology")
        if self.branches < 1 or self.houses_per_bus < 1:
            raise ValueError("network.branches and houses_per_bus must be >= 1")
        if self.trade_capacity_factor < 0:
            raise ValueError("network.trade_capacity_factor must be >= 0")
        return self


class DayAheadConfig(_Model):
    enabled: bool = False
    gate_closure: Clock = time(12)
    forecast_noise_std: float = 0.1

    @model_validator(mode="after")
    def _check(self) -> Self:
        if self.forecast_noise_std < 0:
            raise ValueError("market.day_ahead.forecast_noise_std must be >= 0")
        return self


class MarketConfig(_Model):
    mechanism: Literal["grid_only", "double_auction", "continuous"] = "double_auction"
    price_rule: Literal["midpoint", "mcafee"] = "midpoint"
    k: float = 0.5
    day_ahead: DayAheadConfig = DayAheadConfig()

    @model_validator(mode="after")
    def _check(self) -> Self:
        if not 0 <= self.k <= 1:
            raise ValueError("market.k must be in [0, 1]")
        return self


class StrategyAssignment(_Model):
    name: str = "passive"
    share: float | None = None
    houses: list[int] | None = None
    params: dict[str, Any] = {}

    @model_validator(mode="after")
    def _check(self) -> Self:
        if (self.share is None) == (self.houses is None):
            raise ValueError(
                f"strategy {self.name!r}: set exactly one of share, houses"
            )
        return self


class OutputConfig(_Model):
    dir: Path = Path("results")
    run_id: str | None = None
    write_csv: bool = True


class SimConfig(_Model):
    run: RunConfig = RunConfig()
    location: LocationConfig = LocationConfig()
    weather: WeatherConfig = WeatherConfig()
    houses: HousesConfig = HousesConfig()
    tariff: TariffConfig = TariffConfig()
    network: NetworkConfig = NetworkConfig()
    market: MarketConfig = MarketConfig()
    strategies: list[StrategyAssignment] = [StrategyAssignment(share=1.0)]
    output: OutputConfig = OutputConfig()

    @model_validator(mode="after")
    def _check(self) -> Self:
        total = sum(s.share for s in self.strategies if s.share is not None)
        if total > 1 + SHARE_TOL:
            raise ValueError(f"strategy shares sum to {total} > 1")
        listed = [i for s in self.strategies for i in s.houses or []]
        if len(listed) != len(set(listed)):
            raise ValueError("a house is listed under more than one strategy")
        bad = [i for i in listed if not 0 <= i < self.houses.count]
        if bad:
            raise ValueError(f"strategy house ids out of range: {bad}")
        return self


def _merge(base: Any, extra: Any) -> Any:
    """Merge ``extra`` into ``base``: dicts merge by key, anything else replaces."""
    if isinstance(base, dict) and isinstance(extra, dict):
        out = dict(base)
        for k, v in extra.items():
            out[k] = _merge(base[k], v) if k in base else v
        return out
    return extra


def _set(data: dict[str, Any], override: str) -> None:
    key, sep, raw = override.partition("=")
    if not sep:
        raise ValueError(f"override must be key=value: {override!r}")
    *path, last = key.strip().split(".")
    node: Any = data
    for part in path:
        node = node[int(part)] if isinstance(node, list) else node.setdefault(part, {})
    value = yaml.safe_load(raw)
    if isinstance(node, list):
        node[int(last)] = value
    else:
        node[last] = value


def load_config(path: Path | None, overrides: Sequence[str] = ()) -> SimConfig:
    """Load defaults, merge the YAML file at ``path``, then apply ``key.path=value``."""
    data: dict[str, Any] = SimConfig().model_dump(mode="json")
    if path is not None:
        data = _merge(data, yaml.safe_load(Path(path).read_text()) or {})
    for o in overrides:
        _set(data, o)
    return SimConfig.model_validate(data)
