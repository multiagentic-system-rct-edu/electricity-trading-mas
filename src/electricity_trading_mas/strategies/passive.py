"""Baseline strategy that never trades locally."""

from collections.abc import Mapping
from typing import Any

import numpy as np

from electricity_trading_mas.strategies.base import (
    Action,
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

    def on_result(self, result: StepResult) -> None:
        """Ignore the result."""
