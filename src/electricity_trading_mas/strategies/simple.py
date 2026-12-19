"""Fixed-price strategies: truthful and greedy."""

from collections.abc import Mapping
from typing import Any

import numpy as np

from electricity_trading_mas.market.clearing import Side
from electricity_trading_mas.strategies.base import Observation, register
from electricity_trading_mas.strategies.pricing import MarginStrategy


@register("truthful")
class Truthful(MarginStrategy):
    """Bids the grid alternative: buyers retail, sellers feed-in."""

    def __init__(self, params: Mapping[str, Any], rng: np.random.Generator) -> None:
        super().__init__()

    def margin(self, side: Side, obs: Observation) -> float:
        """Always 0."""
        return 0.0


@register("greedy")
class Greedy(MarginStrategy):
    """Shades the truthful price by a fixed ``margin`` of the spread (default 0.3)."""

    def __init__(self, params: Mapping[str, Any], rng: np.random.Generator) -> None:
        super().__init__()
        self.fixed = float(params.get("margin", 0.3))

    def margin(self, side: Side, obs: Observation) -> float:
        """Return the fixed margin."""
        return self.fixed

    def day_ahead_margin(self, side: Side, hour: int) -> float:
        """Return the fixed margin."""
        return self.fixed
