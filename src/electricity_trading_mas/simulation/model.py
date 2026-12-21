"""The Mesa model: builds the world from config and runs the step phases."""

from collections.abc import Mapping
from datetime import datetime

import mesa
import numpy as np

from electricity_trading_mas.analytics.log import StepLog
from electricity_trading_mas.config import SimConfig, StrategyAssignment
from electricity_trading_mas.market.clearing import Order, Trade, average_price
from electricity_trading_mas.market.tariff import grid_prices
from electricity_trading_mas.physics.houses import build_house_specs, largest_remainder
from electricity_trading_mas.physics.network import build_network
from electricity_trading_mas.physics.profiles import load_energy, pv_energy
from electricity_trading_mas.physics.timeindex import simulation_index
from electricity_trading_mas.physics.weather import weather_series
from electricity_trading_mas.simulation.agents import GridOperator, House, Market
from electricity_trading_mas.strategies import (
    Strategy,
    make_strategy,
    registered_name,
)


def assign_strategies(
    strategies: list[StrategyAssignment],
    house_ids: list[int],
    rng: np.random.Generator,
) -> dict[int, StrategyAssignment]:
    """Map houses to strategies: listed houses first, then shares in random order.

    Random order keeps strategy groups from sitting on one part of the feeder.
    Houses left over when shares sum below 1 get ``passive``.
    """
    out = {h: s for s in strategies for h in s.houses or []}
    rest = [int(h) for h in rng.permutation([h for h in house_ids if h not in out])]
    shared = [s for s in strategies if s.share is not None]
    total = sum(s.share or 0.0 for s in shared)
    if total < 1:
        shared.append(StrategyAssignment(name="passive", share=1 - total))
    counts = largest_remainder([s.share or 0.0 for s in shared], len(rest))
    it = iter(rest)
    for s, n in zip(shared, counts, strict=True):
        for _ in range(n):
            out[next(it)] = s
    return out


class EnergyMarketModel(mesa.Model):
    """Local energy market: houses, a market and a grid operator.

    ``strategies`` maps house ids to existing strategy objects, which replace
    the configured ones (e.g. to keep learned state across runs).
    """

    def __init__(
        self, config: SimConfig, strategies: Mapping[int, Strategy] | None = None
    ) -> None:
        seed = config.run.seed
        super().__init__(rng=seed)
        self.config = config
        self.index = simulation_index(config.run, config.location.timezone)
        step_hours = config.run.step_minutes / 60
        count = config.houses.count
        weather_seq, population_seq, assign_seq, *house_seqs, market_seq = (
            np.random.SeedSequence(seed).spawn(4 + count)
        )
        weather = weather_series(
            config.weather,
            config.location,
            self.index,
            np.random.default_rng(weather_seq),
        )
        prices = grid_prices(config.tariff, self.index)
        specs = build_house_specs(config.houses, np.random.default_rng(population_seq))
        self.network = build_network(config.network, [s.id for s in specs])
        assigned = assign_strategies(
            config.strategies, [s.id for s in specs], np.random.default_rng(assign_seq)
        )
        injected = strategies or {}

        self.market = Market(self, config, prices, np.random.default_rng(market_seq))
        self.grid_operator = GridOperator(self, config, self.network, step_hours)
        self.houses: list[House] = []
        for spec, seq in zip(specs, house_seqs, strict=True):
            load_rng, strategy_rng, forecast_rng = (
                np.random.default_rng(s) for s in seq.spawn(3)
            )
            load = load_energy(spec, self.index, step_hours, load_rng)
            pv = (
                pv_energy(spec.pv, weather, step_hours)
                if spec.pv
                else np.zeros(len(self.index))
            )
            a = assigned[spec.id]
            if spec.id in injected:
                strategy = injected[spec.id]
                name = registered_name(strategy) or type(strategy).__name__
            else:
                strategy, name = make_strategy(a.name, a.params, strategy_rng), a.name
            house = House(
                self,
                spec,
                strategy,
                name,
                load,
                pv,
                step_hours,
                forecast_rng,
                config.market.day_ahead.forecast_noise_std,
            )
            house.market, house.grid_operator = self.market, self.grid_operator
            self.houses.append(house)
        by_id = {h.spec.id: h for h in self.houses}
        self.market.houses = self.grid_operator.houses = by_id
        self.market.grid_operator = self.grid_operator
        self.grid_operator.market = self.market

        run_id = config.output.run_id or f"{datetime.now():%Y%m%d-%H%M%S}-seed{seed}"
        self.log = StepLog(run_id, seed)
        self.step_index = 0
        self.running = True

    def step(self) -> None:
        """Run one step through all phases, in order."""
        if not self.running:
            return
        t = self.step_index
        self.market.broadcast(t)
        if self.config.market.day_ahead.enabled:
            for h in self.houses:
                h.plan_day_ahead()
            self.market.clear_day_ahead()
            if self.config.network.trade_limits:
                self.grid_operator.limit_day_ahead()
            self.market.distribute_day_ahead()
        for h in self.houses:
            h.decide(t)
        self.grid_operator.check_physical(t)
        for h in self.houses:
            h.submit_order()
        self.market.clear(t)
        if self.config.network.trade_limits:
            self.grid_operator.limit_trades(t)
        self.market.distribute()
        for h in self.houses:
            h.settle(t)
        self._log(t)
        self.step_index += 1
        self.running = self.step_index < len(self.index)

    def run(self) -> StepLog:
        """Run to the end and return the log."""
        while self.running:
            self.step()
        return self.log

    def _log(self, t: int) -> None:
        ts = self.index[t]
        log = self.log
        for h in self.houses:
            o, f = h.order, h.fill
            log.add("houses", t, ts, {
                "house_id": h.spec.id,
                "house_type": h.spec.type,
                "strategy": h.strategy_name,
                "load_kwh": h.load_kwh_now,
                "pv_kwh": h.pv_kwh_now,
                "curtailed_kwh": h.curtailed_kwh,
                "battery_flow_kwh": h.battery_flow_kwh,
                "soc_kwh": h.soc_kwh,
                "order_side": o.side if o else None,
                "order_price": o.price if o else None,
                "order_quantity": o.quantity if o else None,
                "filled_kwh": f.quantity if f else 0.0,
                "committed_kwh": h.committed_kwh,
                "day_ahead_paid": h.day_ahead_paid,
                "day_ahead_received": h.day_ahead_received,
                "fill_price": f.price if f else None,
                "grid_import_kwh": h.grid_import_kwh,
                "grid_export_kwh": h.grid_export_kwh,
                "paid": h.paid,
                "received": h.received,
                "balance": h.balance,
                "line_loading": h.line_loading,
            })  # fmt: skip
        m = self.market
        stages = [("intraday", m.orders, m.trades_cleared, m.trades_final)]
        if self.config.market.day_ahead.enabled:
            stages.append((
                "day_ahead",
                m.day_ahead_orders.get(t, []),
                m.day_ahead_cleared.get(t, []),
                m.day_ahead_final.get(t, []),
            ))  # fmt: skip
        for stage, orders, before, after in stages:
            self._log_market(t, stage, orders, before, after)
        g = self.grid_operator
        for line, flow in g.flows.items():
            log.add("lines", t, ts, {
                "line": line,
                "flow_kwh": flow,
                "capacity_kw": self.network.capacity_kw[line],
                "curtailed_kwh": g.curtailed_by_line[line],
                "trade_used_kwh": g.trade_used.get(line, 0.0),
                "trade_cut_kwh": g.trade_cut[line],
            })  # fmt: skip

    def _log_market(
        self,
        t: int,
        stage: str,
        orders: list[Order],
        cleared: list[Trade],
        final: list[Trade],
    ) -> None:
        ts, m = self.index[t], self.market
        volume = sum(x.quantity for x in final)
        self.log.add("market", t, ts, {
            "stage": stage,
            "mechanism": self.config.market.mechanism,
            "retail_price": float(m.prices["retail"].iloc[t]),
            "feed_in_price": float(m.prices["feed_in"].iloc[t]),
            "buyer_price": average_price(final, "buyer_price"),
            "seller_price": average_price(final, "seller_price"),
            "volume_kwh": volume,
            "volume_cut_kwh": sum(x.quantity for x in cleared) - volume,
            "n_bids": sum(o.side == "buy" for o in orders),
            "n_asks": sum(o.side == "sell" for o in orders),
            "budget_surplus": sum(
                x.quantity * (x.buyer_price - x.seller_price) for x in final
            ),
        })  # fmt: skip
        for before, after in zip(cleared, final, strict=True):
            self.log.add("trades", t, ts, {
                "stage": stage,
                "seller": before.seller,
                "buyer": before.buyer,
                "quantity_cleared": before.quantity,
                "quantity_final": after.quantity,
                "buyer_price": before.buyer_price,
                "seller_price": before.seller_price,
            })  # fmt: skip
