"""Mesa agents that exchange data only through their inboxes."""

import math
from collections import defaultdict
from typing import TypeVar

import mesa
import numpy as np
import pandas as pd

from electricity_trading_mas.config import SimConfig
from electricity_trading_mas.market.clearing import (
    Fill,
    Order,
    Trade,
    average_price,
    clear,
    fills_from_trades,
)
from electricity_trading_mas.market.day_ahead import day_ahead_gates
from electricity_trading_mas.market.order_book import continuous_clear
from electricity_trading_mas.physics.battery import battery_flow, next_soc
from electricity_trading_mas.physics.houses import HouseSpec
from electricity_trading_mas.physics.network import (
    Network,
    apply_trade_limits,
    curtail_exports,
    line_flows,
    path_loading,
    trade_legs,
)
from electricity_trading_mas.simulation.messages import (
    Commitment,
    Curtailment,
    DayAheadBid,
    DayAheadInfo,
    DayAheadTrade,
    LineLoading,
    MarketInfo,
    MeterReading,
)
from electricity_trading_mas.strategies import (
    DayAheadObservation,
    Observation,
    StepResult,
    Strategy,
)

T = TypeVar("T")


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


def _clip_order(
    o: Order | None, house_id: int, need: float, feed_in: float, retail: float
) -> Order | None:
    """Keep an order on the side of ``need`` (+ buy), up to it, priced in bounds."""
    if o is None or not math.isfinite(o.price) or not math.isfinite(o.quantity):
        return None
    if o.quantity <= 0 or need == 0 or o.side != ("buy" if need > 0 else "sell"):
        return None
    price = min(max(o.price, feed_in), retail)
    return Order(house_id, o.side, price, min(o.quantity, abs(need)))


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
        forecast_rng: np.random.Generator,
        forecast_noise_std: float,
    ) -> None:
        super().__init__(model)
        self.spec = spec
        self.forecast_rng = forecast_rng
        self.forecast_noise_std = forecast_noise_std
        self.commitments: dict[int, Fill] = {}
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
        self.committed: Fill | None = None
        self.committed_kwh = 0.0
        self.day_ahead_paid = 0.0
        self.day_ahead_received = 0.0
        self.order: Order | None = None
        self.fill: Fill | None = None
        self.grid_import_kwh = 0.0
        self.grid_export_kwh = 0.0
        self.paid = 0.0
        self.received = 0.0
        self._info: MarketInfo | None = None

    def _flow(
        self, net_kwh: float, setpoint_kw: float | None, soc: float | None = None
    ) -> float:
        b, soc = self.spec.battery, self.soc_kwh if soc is None else soc
        if b is None or soc is None:
            return 0.0
        return battery_flow(
            b, soc, net_kwh, self.step_hours, self.spec.battery_rule, setpoint_kw
        )

    def _forecast_net(self, gross: np.ndarray) -> np.ndarray:
        """Apply the default battery rule to forecast load - PV."""
        b, soc = self.spec.battery, self.soc_kwh
        if b is None or soc is None:
            return gross
        out = []
        for x in gross:
            flow = self._flow(float(x), None, soc)
            soc = next_soc(b, soc, flow, self.step_hours)
            out.append(x + flow)
        return np.array(out)

    def plan_day_ahead(self) -> None:
        """At gate closure, forecast the delivery steps and send day-ahead bids."""
        for info in self.take(DayAheadInfo):
            s, std = info.steps, self.forecast_noise_std
            noise = self.forecast_rng.normal(0.0, std, size=(2, len(s)))
            load = np.maximum(self.load_series[s] * (1 + noise[0]), 0.0)
            pv = np.maximum(self.pv_series[s] * (1 + noise[1]), 0.0)
            net = self._forecast_net(load - pv)
            obs = DayAheadObservation(
                house_id=self.spec.id,
                house_type=self.spec.type,
                step_hours=self.step_hours,
                steps=s,
                timestamps=info.timestamps,
                load_kwh=load,
                pv_kwh=pv,
                net_kwh=net,
                retail_price=info.retail_price,
                feed_in_price=info.feed_in_price,
                soc_kwh=self.soc_kwh,
                battery=self.spec.battery,
                balance=self.balance,
            )
            orders = self.strategy.decide_day_ahead(obs)
            assert self.market is not None
            for i, o in enumerate(list(orders)[: len(s)]):
                f, r = float(info.feed_in_price[i]), float(info.retail_price[i])
                order = _clip_order(o, self.spec.id, float(net[i]), f, r)
                if order is not None:
                    self.send(self.market, DayAheadBid(int(s[i]), order))

    def decide(self, step: int) -> None:
        """Build the observation, ask the strategy, report the meter reading."""
        self._clear_step_state()
        (info,) = self.take(MarketInfo)
        self._info = info
        for c in self.take(Commitment):
            self.commitments[c.step] = c.fill
        self.committed = self.commitments.pop(step, None)
        if self.committed is not None:
            q = self.committed.quantity
            self.committed_kwh = q if self.committed.side == "buy" else -q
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
            net_kwh=load - pv + flow - self.committed_kwh,
            committed_kwh=self.committed_kwh,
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
        assert self._info is not None
        return _clip_order(
            self.order,
            self.spec.id,
            self.net_kwh - self.committed_kwh,
            self._info.feed_in_price,
            self._info.retail_price,
        )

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
        c = self.committed
        ahead = c.quantity * c.price if c else 0.0
        self.day_ahead_paid = ahead if c and c.side == "buy" else 0.0
        self.day_ahead_received = ahead if c and c.side == "sell" else 0.0
        rest = self.net_kwh - self.committed_kwh
        self.grid_import_kwh = max(rest, 0.0) - bought
        self.grid_export_kwh = max(-rest, 0.0) - sold
        self.paid = (
            (local if bought else 0.0)
            + self.grid_import_kwh * self._info.retail_price
            + self.day_ahead_paid
        )
        self.received = (
            (local if sold else 0.0)
            + self.grid_export_kwh * self._info.feed_in_price
            + self.day_ahead_received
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
                committed=self.committed,
                curtailed_kwh=self.curtailed_kwh,
                grid_import_kwh=self.grid_import_kwh,
                grid_export_kwh=self.grid_export_kwh,
                paid=self.paid,
                received=self.received,
                balance=self.balance,
                soc_kwh=self.soc_kwh,
            )
        )


class Market(MailboxAgent):
    """Collects orders, clears them and sends fills."""

    def __init__(
        self,
        model: mesa.Model,
        config: SimConfig,
        prices: pd.DataFrame,
        rng: np.random.Generator,
    ) -> None:
        super().__init__(model)
        self.cfg = config.market
        self.arrival_rng = rng
        self.trade_limits = config.network.trade_limits
        self.prices = prices
        self.index = pd.DatetimeIndex(prices.index)
        self.houses: dict[int, House] = {}
        self.grid_operator: GridOperator | None = None
        self.orders: list[Order] = []
        self.trades_cleared: list[Trade] = []
        self.trades_final: list[Trade] = []
        self.buyer_price: float | None = None
        self.seller_price: float | None = None
        ahead = self.cfg.day_ahead
        self.gates = (
            day_ahead_gates(self.index, ahead.gate_closure) if ahead.enabled else {}
        )
        self.day_ahead_orders: dict[int, list[Order]] = defaultdict(list)
        self.day_ahead_cleared: dict[int, list[Trade]] = {}
        self.day_ahead_final: dict[int, list[Trade]] = {}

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
        if step in self.gates:
            s = self.gates[step]
            gate = DayAheadInfo(
                s,
                self.index[s],
                self.prices["retail"].to_numpy()[s],
                self.prices["feed_in"].to_numpy()[s],
            )
            for house in self.houses.values():
                self.send(house, gate)

    def clear_day_ahead(self) -> None:
        """Clear day-ahead bids per delivery step with the periodic auction."""
        by_step: dict[int, list[Order]] = defaultdict(list)
        for b in self.take(DayAheadBid):
            by_step[b.step].append(b.order)
        for s, orders in by_step.items():
            self.day_ahead_orders[s] = orders
            trades = clear(orders, "double_auction", self.cfg.price_rule, self.cfg.k)
            self.day_ahead_cleared[s] = trades
            self.day_ahead_final[s] = trades
            if self.trade_limits:
                assert self.grid_operator is not None
                for t in trades:
                    self.send(self.grid_operator, DayAheadTrade(s, t))
            if not trades:
                self._commit(s, [])
        if not self.trade_limits:
            for s in by_step:
                self._commit(s, self.day_ahead_cleared[s])

    def distribute_day_ahead(self) -> None:
        """Send houses their day-ahead positions from the final trades."""
        by_step: dict[int, list[Trade]] = defaultdict(list)
        for m in self.take(DayAheadTrade):
            by_step[m.step].append(m.trade)
        for s, trades in by_step.items():
            self._commit(s, trades)

    def _commit(self, step: int, trades: list[Trade]) -> None:
        self.day_ahead_final[step] = trades
        for hid, fill in fills_from_trades(trades).items():
            self.send(self.houses[hid], Commitment(step, fill))

    def clear(self, step: int) -> None:
        """Clear the received orders; with trade limits, ask the grid operator."""
        self.orders = self.take(Order)
        if self.cfg.mechanism == "continuous":
            self.trades_cleared = continuous_clear(
                self.orders, self.cfg.k, self.arrival_rng
            )
        else:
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
        self.buyer_price = average_price(final, "buyer_price")
        self.seller_price = average_price(final, "seller_price")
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
        self.committed: dict[int, list[Trade]] = {}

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

    def _limit(self, trades: list[Trade]) -> tuple[list[Trade], dict[str, float]]:
        return apply_trade_limits(
            self.network,
            trades,
            self.step_hours,
            self.cfg.trade_capacity_factor,
            self.cfg.trade_limit_mode == "reject",
        )

    def limit_day_ahead(self) -> None:
        """Limit day-ahead trades per delivery step and send them back."""
        by_step: dict[int, list[Trade]] = defaultdict(list)
        for m in self.take(DayAheadTrade):
            by_step[m.step].append(m.trade)
        assert self.market is not None
        for s, trades in by_step.items():
            self.committed[s], _ = self._limit(trades)
            for t in self.committed[s]:
                self.send(self.market, DayAheadTrade(s, t))

    def limit_trades(self, step: int) -> None:
        """Shrink received trades to the capacity left after day-ahead trades."""
        ahead = self.committed.pop(step, [])
        trades = self.take(Trade)
        final, self.trade_used = self._limit(ahead + trades)
        final = final[len(ahead) :]
        for before, after in zip(trades, final, strict=True):
            for line, _ in trade_legs(self.network, before.seller, before.buyer):
                self.trade_cut[line] += before.quantity - after.quantity
        assert self.market is not None
        for t in final:
            self.send(self.market, t)
