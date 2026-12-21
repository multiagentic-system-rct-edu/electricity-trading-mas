"""Baseline strategy that never trades locally."""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from electricity_trading_mas.market.clearing import Order
from electricity_trading_mas.strategies.base import (
    Action,
    DayAheadObservation,
    Observation,
    StepResult,
    register,
)


@register("passive")
class Passive:
    """Sends no order; everything settles with the grid."""

    def __init__(self, params: Mapping[str, Any], rng: np.random.Generator) -> None:
        pass

    def decide(self, obs: Observation) -> Action:
        """Return an empty action."""
        return Action()

    def decide_day_ahead(self, obs: DayAheadObservation) -> Sequence[Order | None]:
        """Return no orders."""
        return []

    def on_result(self, result: StepResult) -> None:
        """Ignore the result."""
