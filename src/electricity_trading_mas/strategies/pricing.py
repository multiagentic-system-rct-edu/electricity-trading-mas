"""Shared order logic: trade the whole residual at a margin of the price spread."""

from collections.abc import Sequence

from electricity_trading_mas.market.clearing import Order, Side
from electricity_trading_mas.strategies.base import (
    Action,
    DayAheadObservation,
    Observation,
    StepResult,
)


def spread_price(side: Side, margin: float, retail: float, feed_in: float) -> float:
    """Truthful price (buy: retail, sell: feed-in) moved ``margin`` of the spread."""
    spread = retail - feed_in
    return retail - margin * spread if side == "buy" else feed_in + margin * spread


def surplus_share(
    order: Order, result: StepResult, retail: float, feed_in: float
) -> float:
    """Share of the spread the order gained over the grid, per kWh ordered (0..1)."""
    spread = retail - feed_in
    if result.fill is None or spread <= 0 or order.quantity <= 0:
        return 0.0
    f = result.fill
    gain = retail - f.price if order.side == "buy" else f.price - feed_in
    return f.quantity * gain / (order.quantity * spread)


class MarginStrategy:
    """Orders the whole residual at the margin returned by ``margin``.

    Subclasses set ``margin``; ``day_ahead_margin`` defaults to it.
    """

    def __init__(self) -> None:
        self.last: Order | None = None
        self.last_obs: Observation | None = None

    def margin(self, side: Side, obs: Observation) -> float:
        """Return the margin in [0, 1] for this step's order."""
        raise NotImplementedError

    def day_ahead_margin(self, side: Side, hour: int) -> float:
        """Return the margin for a day-ahead order delivered at ``hour``."""
        return 0.0

    def decide(self, obs: Observation) -> Action:
        """Order the residual, or nothing if there is none."""
        self.last_obs = obs
        if obs.net_kwh == 0:
            self.last = None
            return Action()
        side: Side = "buy" if obs.net_kwh > 0 else "sell"
        m = min(max(self.margin(side, obs), 0.0), 1.0)
        price = spread_price(side, m, obs.retail_price, obs.feed_in_price)
        self.last = Order(obs.house_id, side, price, abs(obs.net_kwh))
        return Action(self.last)

    def decide_day_ahead(self, obs: DayAheadObservation) -> Sequence[Order | None]:
        """Order each step's forecast residual at ``day_ahead_margin``."""
        out: list[Order | None] = []
        for net, r, f, ts in zip(
            obs.net_kwh,
            obs.retail_price,
            obs.feed_in_price,
            obs.timestamps,
            strict=True,
        ):
            if net == 0:
                out.append(None)
                continue
            side: Side = "buy" if net > 0 else "sell"
            m = min(max(self.day_ahead_margin(side, ts.hour), 0.0), 1.0)
            price = spread_price(side, m, float(r), float(f))
            out.append(Order(obs.house_id, side, price, abs(float(net))))
        return out

    def on_result(self, result: StepResult) -> None:
        """Ignore the result."""
