"""Mesa agents that exchange data only through their inboxes."""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TypeVar

import mesa
import numpy as np
import pandas as pd

from electricity_trading_mas.battery import battery_flow, next_soc
from electricity_trading_mas.config import SimConfig
from electricity_trading_mas.houses import HouseSpec
from electricity_trading_mas.market import Fill, Order, Trade, clear, fills_from_trades
from electricity_trading_mas.network import (
    Network,
    apply_trade_limits,
    curtail_exports,
    line_flows,
    path_loading,
    trade_legs,
)
from electricity_trading_mas.strategy import Observation, StepResult, Strategy

T = TypeVar("T")


@dataclass(frozen=True)
class MarketInfo:
    """Grid prices for the step and the last clearing result."""

    step: int
    timestamp: pd.Timestamp
    retail_price: float
    feed_in_price: float
    last_buyer_price: float | None
    last_seller_price: float | None
    last_volume_kwh: float


@dataclass(frozen=True)
class MeterReading:
    """A house's planned net injection (+ export) and how much PV it could cut."""

    house_id: int
    injection_kwh: float
    curtailable_kwh: float


@dataclass(frozen=True)
class Curtailment:
    """PV energy a house must not export this step."""

    curtailed_kwh: float


@dataclass(frozen=True)
class LineLoading:
    """Highest loading on the house's path to the grid this step."""

    loading: float


class MailboxAgent(mesa.Agent):
    """Agent with an inbox; others only ``send`` to it."""

    def __init__(self, model: mesa.Model) -> None:
        super().__init__(model)
        self.inbox: list[object] = []

    def send(self, to: "MailboxAgent", msg: object) -> None:
        """Put ``msg`` into another agent's inbox."""
        to.inbox.append(msg)

    def take(self, kind: type[T]) -> list[T]:
        """Remove and return the inbox messages of one type, in arrival order."""
        mine = [m for m in self.inbox if isinstance(m, kind)]
        self.inbox = [m for m in self.inbox if not isinstance(m, kind)]
        return mine


class House(MailboxAgent):
    """A household: load, PV, optional battery and a strategy.

    Attributes after a step hold its current state for live views.
    """

    def __init__(
        self,
        model: mesa.Model,
        spec: HouseSpec,
        strategy: Strategy,
        strategy_name: str,
        load_kwh: np.ndarray,
        pv_kwh: np.ndarray,
        step_hours: float,
    ) -> None:
        super().__init__(model)
        self.spec = spec
        self.strategy = strategy
        self.strategy_name = strategy_name
        self.load_series = load_kwh
        self.pv_series = pv_kwh
        self.step_hours = step_hours
        self.market: Market | None = None
        self.grid_operator: GridOperator | None = None
        self.soc_kwh: float | None = spec.soc_initial_kwh if spec.battery else None
        self.line_loading = 0.0
        self.balance = 0.0
        self._clear_step_state()

    def _clear_step_state(self) -> None:
        self.load_kwh_now = 0.0
        self.pv_kwh_now = 0.0
        self.net_kwh = 0.0
        self.battery_flow_kwh = 0.0
        self.curtailed_kwh = 0.0
        self.order: Order | None = None
        self.fill: Fill | None = None
        self.grid_import_kwh = 0.0
        self.grid_export_kwh = 0.0
        self.paid = 0.0
        self.received = 0.0
        self._info: MarketInfo | None = None

    def _flow(self, net_kwh: float, setpoint_kw: float | None) -> float:
        b = self.spec.battery
        if b is None or self.soc_kwh is None:
            return 0.0
        return battery_flow(
            b,
            self.soc_kwh,
            net_kwh,
            self.step_hours,
            self.spec.battery_rule,
            setpoint_kw,
        )

    def decide(self, step: int) -> None:
        """Build the observation, ask the strategy, report the meter reading."""
        self._clear_step_state()
        (info,) = self.take(MarketInfo)
        self._info = info
        load, pv = float(self.load_series[step]), float(self.pv_series[step])
        self.load_kwh_now, self.pv_kwh_now = load, pv
        flow = self._flow(load - pv, None)
        obs = Observation(
            step=step,
            timestamp=info.timestamp,
            house_id=self.spec.id,
            house_type=self.spec.type,
            step_hours=self.step_hours,
            load_kwh=load,
            pv_kwh=pv,
            soc_kwh=self.soc_kwh,
            battery=self.spec.battery,
            net_kwh=load - pv + flow,
            retail_price=info.retail_price,
            feed_in_price=info.feed_in_price,
            last_buyer_price=info.last_buyer_price,
            last_seller_price=info.last_seller_price,
            last_volume_kwh=info.last_volume_kwh,
            line_loading=self.line_loading,
            balance=self.balance,
        )
        action = self.strategy.decide(obs)
        setpoint = action.battery_setpoint_kw
        if setpoint is not None and math.isfinite(setpoint):
            flow = self._flow(load - pv, setpoint)
        self.battery_flow_kwh = flow
        self.net_kwh = load - pv + flow
        self.order = action.order
        assert self.grid_operator is not None
        export = max(-self.net_kwh, 0.0)
        self.send(
            self.grid_operator,
            MeterReading(self.spec.id, -self.net_kwh, min(export, pv)),
        )

    def _valid_order(self) -> Order | None:
        o, r = self.order, self.net_kwh
        if o is None or not math.isfinite(o.price) or not math.isfinite(o.quantity):
            return None
        if o.quantity <= 0 or o.side != ("buy" if r > 0 else "sell") or r == 0:
            return None
        return Order(self.spec.id, o.side, o.price, min(o.quantity, abs(r)))

    def submit_order(self) -> None:
        """Apply curtailment, then send the clipped order to the market."""
        self.curtailed_kwh = sum(c.curtailed_kwh for c in self.take(Curtailment))
        self.net_kwh += self.curtailed_kwh
        self.order = self._valid_order()
        if self.order is not None:
            assert self.market is not None
            self.send(self.market, self.order)

    def settle(self, step: int) -> None:
        """Settle the unmatched rest with the grid and report to the strategy."""
        assert self._info is not None
        fills = self.take(Fill)
        self.fill = fills[0] if fills else None
        loadings = self.take(LineLoading)
        if loadings:
            self.line_loading = loadings[-1].loading
        bought = self.fill.quantity if self.fill and self.fill.side == "buy" else 0.0
        sold = self.fill.quantity if self.fill and self.fill.side == "sell" else 0.0
        local = self.fill.quantity * self.fill.price if self.fill else 0.0
        self.grid_import_kwh = max(self.net_kwh, 0.0) - bought
        self.grid_export_kwh = max(-self.net_kwh, 0.0) - sold
        self.paid = (
            local if bought else 0.0
        ) + self.grid_import_kwh * self._info.retail_price
        self.received = (local if sold else 0.0) + (
            self.grid_export_kwh * self._info.feed_in_price
        )
        self.balance += self.received - self.paid
        if self.spec.battery and self.soc_kwh is not None:
            self.soc_kwh = next_soc(
                self.spec.battery, self.soc_kwh, self.battery_flow_kwh, self.step_hours
            )
        self.strategy.on_result(
            StepResult(
                step=step,
                fill=self.fill,
                curtailed_kwh=self.curtailed_kwh,
                grid_import_kwh=self.grid_import_kwh,
                grid_export_kwh=self.grid_export_kwh,
                paid=self.paid,
                received=self.received,
                balance=self.balance,
                soc_kwh=self.soc_kwh,
            )
        )


def _avg_price(trades: Sequence[Trade], attr: str) -> float | None:
    volume = sum(t.quantity for t in trades)
    if volume <= 0:
        return None
    return sum(t.quantity * getattr(t, attr) for t in trades) / volume


class Market(MailboxAgent):
    """Collects orders, clears them and sends fills."""

    def __init__(
        self, model: mesa.Model, config: SimConfig, prices: pd.DataFrame
    ) -> None:
        super().__init__(model)
        self.cfg = config.market
        self.trade_limits = config.network.trade_limits
        self.prices = prices
        self.houses: dict[int, House] = {}
        self.grid_operator: GridOperator | None = None
        self.orders: list[Order] = []
        self.trades_cleared: list[Trade] = []
        self.trades_final: list[Trade] = []
        self.buyer_price: float | None = None
        self.seller_price: float | None = None

    def broadcast(self, step: int) -> None:
        """Send this step's grid prices and the last clearing result to houses."""
        ts = self.prices.index[step]
        row = self.prices.iloc[step]
        volume = sum(t.quantity for t in self.trades_final)
        for house in self.houses.values():
            info = MarketInfo(
                step,
                ts,
                float(row["retail"]),
                float(row["feed_in"]),
                self.buyer_price,
                self.seller_price,
                volume,
            )
            self.send(house, info)

    def clear(self, step: int) -> None:
        """Clear the received orders; with trade limits, ask the grid operator."""
        self.orders = self.take(Order)
        self.trades_cleared = clear(
            self.orders, self.cfg.mechanism, self.cfg.price_rule, self.cfg.k
        )
        if self.trade_limits:
            assert self.grid_operator is not None
            for t in self.trades_cleared:
                self.send(self.grid_operator, t)

    def distribute(self) -> None:
        """Send each house its fill from the final trades."""
        final = self.take(Trade) if self.trade_limits else list(self.trades_cleared)
        self.trades_final = final
        self.buyer_price = _avg_price(final, "buyer_price")
        self.seller_price = _avg_price(final, "seller_price")
        for hid, fill in fills_from_trades(final).items():
            self.send(self.houses[hid], fill)


class GridOperator(MailboxAgent):
    """Checks line flows, curtails PV exports and limits trades to capacity."""

    def __init__(
        self, model: mesa.Model, config: SimConfig, network: Network, step_hours: float
    ) -> None:
        super().__init__(model)
        self.cfg = config.network
        self.network = network
        self.step_hours = step_hours
        self.houses: dict[int, House] = {}
        self.market: Market | None = None
        self.flows: dict[str, float] = {}
        self.curtailed_by_line: dict[str, float] = {}
        self.trade_used: dict[str, float] = {}
        self.trade_cut: dict[str, float] = {}

    def check_physical(self, step: int) -> None:
        """Compute flows from meter readings and curtail exports if enabled."""
        readings = {r.house_id: r for r in self.take(MeterReading)}
        inj = {h: r.injection_kwh for h, r in readings.items()}
        cut = dict.fromkeys(inj, 0.0)
        if self.cfg.physical_curtailment:
            can = {h: r.curtailable_kwh for h, r in readings.items()}
            cut = curtail_exports(self.network, inj, can, self.step_hours)
        self.flows = line_flows(self.network, {h: inj[h] - cut[h] for h in inj})
        self.curtailed_by_line = dict.fromkeys(self.network.parent, 0.0)
        for h, c in cut.items():
            for line in self.network.path(self.network.house_node[h]):
                self.curtailed_by_line[line] += c
        zero: dict[str, float] = dict.fromkeys(self.network.parent, 0.0)
        self.trade_used, self.trade_cut = zero, dict(zero)
        for h, house in self.houses.items():
            if cut.get(h, 0.0) > 0:
                self.send(house, Curtailment(cut[h]))
            loading = path_loading(self.network, self.flows, h, self.step_hours)
            self.send(house, LineLoading(loading))

    def limit_trades(self) -> None:
        """Shrink received trades to line capacity and send them back."""
        trades = self.take(Trade)
        final, self.trade_used = apply_trade_limits(
            self.network,
            trades,
            self.step_hours,
            self.cfg.trade_capacity_factor,
            self.cfg.trade_limit_mode == "reject",
        )
        for before, after in zip(trades, final, strict=True):
            for line, _ in trade_legs(self.network, before.seller, before.buyer):
                self.trade_cut[line] += before.quantity - after.quantity
        assert self.market is not None
        for t in final:
            self.send(self.market, t)
