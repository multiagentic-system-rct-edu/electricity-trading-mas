"""Strategy slot: what a house sees, what it may do, and the registry."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

import numpy as np
import pandas as pd

from electricity_trading_mas.market.clearing import Fill, Order
from electricity_trading_mas.physics.battery import BatteryParams


@dataclass(frozen=True)
class Observation:
    """A house's local view at the start of a step.

    ``net_kwh`` is what is left to trade (+ deficit): load - PV after the
    default battery rule, minus the day-ahead position ``committed_kwh`` (+ bought).
    ``line_loading`` is the previous step's highest loading on its path.
    ``balance`` is money received minus paid over all previous steps.
    """

    step: int
    timestamp: pd.Timestamp
    house_id: int
    house_type: str
    step_hours: float
    load_kwh: float
    pv_kwh: float
    soc_kwh: float | None
    battery: BatteryParams | None
    net_kwh: float
    committed_kwh: float
    retail_price: float
    feed_in_price: float
    last_buyer_price: float | None
    last_seller_price: float | None
    last_volume_kwh: float
    line_loading: float
    balance: float


@dataclass(frozen=True)
class DayAheadObservation:
    """A house's view at day-ahead gate closure, one entry per delivery step.

    Load and PV are the house's own noisy forecasts; ``net_kwh`` applies the
    default battery rule to them, starting from the current state of charge.
    """

    house_id: int
    house_type: str
    step_hours: float
    steps: np.ndarray
    timestamps: pd.DatetimeIndex
    load_kwh: np.ndarray
    pv_kwh: np.ndarray
    net_kwh: np.ndarray
    retail_price: np.ndarray
    feed_in_price: np.ndarray
    soc_kwh: float | None
    battery: BatteryParams | None
    balance: float


@dataclass(frozen=True)
class Action:
    """At most one order and an optional battery setpoint in kW (+ charging)."""

    order: Order | None = None
    battery_setpoint_kw: float | None = None


@dataclass(frozen=True)
class StepResult:
    """What happened to a house in a step, given to its strategy."""

    step: int
    fill: Fill | None
    committed: Fill | None
    curtailed_kwh: float
    grid_import_kwh: float
    grid_export_kwh: float
    paid: float
    received: float
    balance: float
    soc_kwh: float | None


class Strategy(Protocol):
    """Decides a house's action each step and may learn from the result."""

    def decide(self, obs: Observation) -> Action:
        """Return the action for this step."""
        ...

    def decide_day_ahead(self, obs: DayAheadObservation) -> Sequence[Order | None]:
        """Return one order (or ``None``) per delivery step; missing = none."""
        ...

    def on_result(self, result: StepResult) -> None:
        """Receive the outcome of the step."""
        ...


@runtime_checkable
class Learner(Protocol):
    """A strategy that learns while ``learning`` is true and is frozen otherwise."""

    learning: bool


StrategyFactory = Callable[[Mapping[str, Any], np.random.Generator], Strategy]
_REGISTRY: dict[str, StrategyFactory] = {}


def register(name: str) -> Callable[[StrategyFactory], StrategyFactory]:
    """Register a strategy factory (or class) under ``name``."""

    def add(factory: StrategyFactory) -> StrategyFactory:
        if name in _REGISTRY:
            raise ValueError(f"strategy {name!r} is already registered")
        _REGISTRY[name] = factory
        return factory

    return add


def make_strategy(
    name: str, params: Mapping[str, Any], rng: np.random.Generator
) -> Strategy:
    """Create a registered strategy with its params and random stream."""
    if name not in _REGISTRY:
        raise KeyError(f"unknown strategy {name!r}; known: {sorted(_REGISTRY)}")
    return _REGISTRY[name](params, rng)


def registered_name(strategy: object) -> str | None:
    """Return the name a strategy's class is registered under, if any."""
    return next((n for n, f in _REGISTRY.items() if f is type(strategy)), None)
