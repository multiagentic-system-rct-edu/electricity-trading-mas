"""Adaptive strategy: ZIP (Zero-Intelligence Plus, Cliff 1997)."""

from collections.abc import Mapping
from typing import Any

import numpy as np

from electricity_trading_mas.market.clearing import Side
from electricity_trading_mas.strategies.base import Observation, StepResult, register
from electricity_trading_mas.strategies.pricing import MarginStrategy


@register("adaptive")
class Adaptive(MarginStrategy):
    """Moves its margin after each step toward a target near the last market price.

    A filled order makes the house greedier, an unfilled one less greedy, if the
    market price says its price could move. Margins are kept per side.
    Params: ``beta`` learning rate, ``gamma`` momentum, ``r_max`` and ``a_max``
    relative and absolute (share of spread) target perturbation, ``margin_init``
    [min, max] of the random initial margin.
    """

    def __init__(self, params: Mapping[str, Any], rng: np.random.Generator) -> None:
        super().__init__()
        self.rng = rng
        self.beta = float(params.get("beta", 0.3))
        self.gamma = float(params.get("gamma", 0.3))
        self.r_max = float(params.get("r_max", 0.05))
        self.a_max = float(params.get("a_max", 0.05))
        lo, hi = params.get("margin_init", (0.05, 0.35))
        self.margins: dict[Side, float] = {
            "buy": float(rng.uniform(lo, hi)),
            "sell": float(rng.uniform(lo, hi)),
        }
        self.momentum: dict[Side, float] = {"buy": 0.0, "sell": 0.0}
        self.filled = 0.0

    def on_result(self, result: StepResult) -> None:
        """Remember how much of the last order was filled."""
        self.filled = result.fill.quantity if result.fill else 0.0

    def _update(self, obs: Observation) -> None:
        o = self.last
        if o is None:
            return
        spread = obs.retail_price - obs.feed_in_price
        if spread <= 0:
            return
        market = obs.last_buyer_price if o.side == "buy" else obs.last_seller_price
        ref = o.price if market is None else market
        filled = self.filled >= o.quantity - 1e-12
        r = self.rng.uniform(0, self.r_max)
        a = self.rng.uniform(0, self.a_max) * spread
        up, down = ref * (1 + r) + a, ref * (1 - r) - a
        if o.side == "sell":
            target = up if filled and o.price <= ref else None
            target = down if not filled and o.price >= ref else target
        else:
            target = down if filled and o.price >= ref else None
            target = up if not filled and o.price <= ref else target
        if target is None:
            return
        g = self.momentum[o.side]
        g = self.gamma * g + (1 - self.gamma) * self.beta * (target - o.price)
        self.momentum[o.side] = g
        price = o.price + g
        m = (
            (obs.retail_price - price) / spread
            if o.side == "buy"
            else (price - obs.feed_in_price) / spread
        )
        self.margins[o.side] = min(max(m, 0.0), 1.0)

    def margin(self, side: Side, obs: Observation) -> float:
        """Update from the last step, then return this side's margin."""
        self._update(obs)
        return self.margins[side]

    def day_ahead_margin(self, side: Side, hour: int) -> float:
        """Return this side's current margin."""
        return self.margins[side]
