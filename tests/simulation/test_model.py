import math

import numpy as np
import pandas as pd
import pytest

from electricity_trading_mas.config import load_config
from electricity_trading_mas.market.clearing import Order
from electricity_trading_mas.simulation.model import EnergyMarketModel
from electricity_trading_mas.strategies import Action, register

BASE = ["houses.count=6", "run.days=2", "run.step_minutes=60", "output.run_id=test"]


@register("truthful_test")
class Truthful:
    def __init__(self, params, rng):
        pass

    def decide(self, obs):
        if obs.net_kwh > 0:
            return Action(Order(obs.house_id, "buy", obs.retail_price, obs.net_kwh))
        if obs.net_kwh < 0:
            return Action(Order(obs.house_id, "sell", obs.feed_in_price, -obs.net_kwh))
        return Action()

    def on_result(self, result):
        pass


@register("invalid_test")
class Invalid:
    def __init__(self, params, rng):
        self.n = 0

    def decide(self, obs):
        self.n += 1
        wrong = "sell" if obs.net_kwh > 0 else "buy"
        right = "buy" if obs.net_kwh > 0 else "sell"
        return Action(
            [
                Order(obs.house_id, wrong, 0.2, 1.0),
                Order(obs.house_id, right, 0.2, 1e6),
                Order(obs.house_id, right, 0.2, 0.0),
                Order(obs.house_id, right, math.nan, 1.0),
                Order(obs.house_id + 1, right, 0.2, 1.0),
            ][self.n % 5]
        )

    def on_result(self, result):
        pass


def run(*overrides, strategies=None):
    return (
        EnergyMarketModel(load_config(None, [*BASE, *overrides]), strategies)
        .run()
        .frames()
    )


def residual(h):
    return h.load_kwh - h.pv_kwh + h.curtailed_kwh + h.battery_flow_kwh


def test_energy_balance_every_house_step():
    h = run("strategies=[{name: truthful_test, share: 1.0}]")["houses"]
    bought = np.where(h.order_side == "buy", h.filled_kwh, 0.0)
    sold = np.where(h.order_side == "sell", h.filled_kwh, 0.0)
    rhs = bought + h.grid_import_kwh - sold - h.grid_export_kwh
    assert np.allclose(residual(h), rhs, atol=1e-9)
    assert (h.grid_import_kwh >= -1e-12).all() and (h.grid_export_kwh >= -1e-12).all()


def test_grid_only_has_no_local_trades():
    f = run(
        "market.mechanism=grid_only", "strategies=[{name: truthful_test, share: 1.0}]"
    )
    assert (f["houses"].filled_kwh == 0).all() and (f["market"].volume_kwh == 0).all()


@pytest.mark.parametrize("rule", ["midpoint", "mcafee"])
def test_double_auction_trades_and_money(rule):
    f = run(
        f"market.price_rule={rule}", "strategies=[{name: truthful_test, share: 1.0}]"
    )
    h, m = f["houses"], f["market"]
    assert (m.volume_kwh > 0).any()
    local = h.filled_kwh * h.fill_price.fillna(0)
    paid = local[h.order_side == "buy"].sum()
    got = local[h.order_side == "sell"].sum()
    assert paid - got == pytest.approx(m.budget_surplus.sum())
    assert (m.budget_surplus >= -1e-12).all()


def test_same_seed_identical_logs():
    a, b = run(), run()
    for t in a:
        pd.testing.assert_frame_equal(a[t], b[t])


def test_different_seed_differs():
    assert not run("run.seed=1")["houses"].equals(run("run.seed=2")["houses"])


def test_step_by_step_equals_run():
    cfg = load_config(None, [*BASE, "strategies=[{name: truthful_test, share: 1.0}]"])
    m = EnergyMarketModel(cfg)
    while m.running:
        m.step()
        last = m.log.last_step()["houses"]
        assert (last.step == m.step_index - 1).all() and len(last) == 6
    full = EnergyMarketModel(cfg).run().frames()
    for t, df in m.log.frames().items():
        pd.testing.assert_frame_equal(df, full[t])
    assert m.step_index == len(m.index) == 48


def test_invalid_orders_clipped():
    h = run(
        "strategies=[{name: invalid_test, share: 1.0}]",
        "houses.types.0.share=0.0",
        "houses.types.1.share=0.5",
        "houses.types.2.share=0.5",
    )["houses"]
    ordered = h[h.order_side.notna()]
    r = residual(ordered)
    assert (ordered.order_quantity <= r.abs() + 1e-12).all()
    assert ((ordered.order_side == "buy") == (r > 0)).all()
    assert (h.order_side.isna().sum()) >= len(h) * 3 / 5 - 6


def test_curtailment_keeps_lines_within_limits():
    tiny = [
        "network.line_capacity_kw=0.3",
        "network.transformer_capacity_kw=0.5",
        "run.start=2026-06-21",
    ]
    on = run(*tiny)["lines"]
    over = on.flow_kwh > on.capacity_kw * 1.0 + 1e-9
    assert not over.any() and (on.curtailed_kwh > 0).any()
    off = run(*tiny, "network.physical_curtailment=false")["lines"]
    assert (off.flow_kwh > off.capacity_kw + 1e-9).any()


def test_trade_limits_logged():
    f = run(
        "network.line_capacity_kw=0.05",
        "network.physical_curtailment=false",
        "strategies=[{name: truthful_test, share: 1.0}]",
    )
    assert (f["market"].volume_cut_kwh > 0).any()
    t = f["trades"]
    assert (t.quantity_final <= t.quantity_cleared + 1e-12).all()
    assert (f["lines"].trade_cut_kwh > 0).any()


def test_injected_strategy_object_used():
    calls = []

    class Spy(Truthful):
        def decide(self, obs):
            calls.append(obs.step)
            return super().decide(obs)

    h = run(strategies={0: Spy(None, None)})["houses"]
    assert calls == list(range(48))
    assert (h[h.house_id == 0].strategy == "Spy").all()


def test_strategy_shares_and_explicit_houses():
    m = EnergyMarketModel(
        load_config(
            None,
            [
                *BASE,
                "strategies=[{name: truthful_test, houses: [5]},"
                " {name: passive, share: 0.5}]",
            ],
        )
    )
    names = [h.strategy_name for h in m.houses]
    assert names[5] == "truthful_test" and names.count("passive") == 5


def test_house_state_attributes_after_step():
    m = EnergyMarketModel(load_config(None, BASE))
    m.step()
    for h in m.houses:
        for a in ("load_kwh_now", "pv_kwh_now", "net_kwh", "line_loading", "soc_kwh"):
            v = getattr(h, a)
            assert v is None or math.isfinite(v)


def test_strategy_groups_not_tied_to_house_order():
    cfg = load_config(
        None,
        [*BASE, "houses.count=20",
         "strategies=[{name: truthful_test, share: 0.5}, {name: passive, share: 0.5}]"],
    )  # fmt: skip
    names = [h.strategy_name for h in EnergyMarketModel(cfg).houses]
    assert names.count("passive") == 10
    assert names != sorted(names) and names != sorted(names, reverse=True)


@register("nan_setpoint_test")
class NanSetpoint(Truthful):
    def decide(self, obs):
        return Action(super().decide(obs).order, battery_setpoint_kw=math.nan)


def test_nan_battery_setpoint_ignored():
    h = run("strategies=[{name: nan_setpoint_test, share: 1.0}]")["houses"]
    assert not h[["battery_flow_kwh", "grid_import_kwh", "paid"]].isna().any().any()
    assert not h[h.house_type == "pv_battery"].soc_kwh.isna().any()


def test_trade_limit_mode_reject():
    f = run("network.line_capacity_kw=0.05", "network.physical_curtailment=false",
            "network.trade_limit_mode=reject",
            "strategies=[{name: truthful_test, share: 1.0}]")  # fmt: skip
    t = f["trades"]
    assert ((t.quantity_final == 0) | (t.quantity_final == t.quantity_cleared)).all()
    assert (t.quantity_final == 0).any()


def test_balance_is_running_money_and_seen_by_strategy():
    seen = []

    class Spy(Truthful):
        def decide(self, obs):
            seen.append(obs.balance)
            return super().decide(obs)

    h = run(
        "strategies=[{name: truthful_test, share: 1.0}]",
        strategies={0: Spy(None, None)},
    )["houses"]
    h0 = h[h.house_id == 0]
    expected = (h0.received - h0.paid).cumsum()
    assert np.allclose(h0.balance, expected)
    assert seen == pytest.approx([0.0, *expected.iloc[:-1]])


def test_market_log_has_tariff():
    m = run()["market"]
    hour = m.timestamp.dt.hour
    day = (hour >= 7) & (hour < 22)
    assert (m.retail_price[day] == 0.30).all() and (m.retail_price[~day] == 0.20).all()
    assert (m.feed_in_price == 0.08).all()


@register("extreme_test")
class Extreme:
    def __init__(self, params, rng):
        pass

    def decide(self, obs):
        side = "buy" if obs.net_kwh > 0 else "sell"
        price = 10.0 if side == "buy" else -10.0
        return Action(Order(obs.house_id, side, price, abs(obs.net_kwh)))

    def on_result(self, result):
        pass


def test_order_prices_clipped_to_tariff():
    f = run("strategies=[{name: extreme_test, share: 1.0}]")
    h = f["houses"].merge(f["market"][["step", "retail_price", "feed_in_price"]])
    o = h[h.order_side.notna()]
    assert (o.order_price <= o.retail_price + 1e-12).all()
    assert (o.order_price >= o.feed_in_price - 1e-12).all()
    t = f["market"].dropna(subset=["buyer_price"])
    assert (t.buyer_price <= t.retail_price + 1e-12).all()
    assert (t.seller_price >= t.feed_in_price - 1e-12).all()


def test_continuous_mechanism_trades_and_balances():
    args = (
        "market.mechanism=continuous",
        "strategies=[{name: truthful_test, share: 1.0}]",
    )
    a, b = run(*args), run(*args)
    h = a["houses"]
    assert (a["market"].volume_kwh > 0).any()
    bought = np.where(h.order_side == "buy", h.filled_kwh, 0.0)
    sold = np.where(h.order_side == "sell", h.filled_kwh, 0.0)
    rhs = bought + h.grid_import_kwh - sold - h.grid_export_kwh
    assert np.allclose(residual(h), rhs, atol=1e-9)
    pd.testing.assert_frame_equal(a["trades"], b["trades"])
