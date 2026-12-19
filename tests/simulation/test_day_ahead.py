from datetime import time

import numpy as np
import pandas as pd
import pytest

from electricity_trading_mas.config import load_config
from electricity_trading_mas.market.clearing import Order
from electricity_trading_mas.market.day_ahead import day_ahead_gates
from electricity_trading_mas.simulation.model import EnergyMarketModel
from electricity_trading_mas.strategies import Action, register

BASE = [
    "houses.count=6",
    "run.days=3",
    "run.step_minutes=60",
    "output.run_id=test",
    "market.day_ahead.enabled=true",
    "strategies=[{name: day_ahead_test, share: 1.0}]",
]


@register("day_ahead_test")
class DayAheadTruthful:
    def __init__(self, params, rng):
        pass

    def decide(self, obs):
        if obs.net_kwh > 0:
            return Action(Order(obs.house_id, "buy", obs.retail_price, obs.net_kwh))
        if obs.net_kwh < 0:
            return Action(Order(obs.house_id, "sell", obs.feed_in_price, -obs.net_kwh))
        return Action()

    def decide_day_ahead(self, obs):
        out = []
        for net, r, f in zip(
            obs.net_kwh, obs.retail_price, obs.feed_in_price, strict=True
        ):
            side = "buy" if net > 0 else "sell"
            out.append(Order(obs.house_id, side, r if net > 0 else f, abs(net)))
        return out

    def on_result(self, result):
        pass


def run(*overrides):
    cfg = load_config(None, [*BASE, *overrides])
    return EnergyMarketModel(cfg).run().frames()


def test_gates_first_day_at_start_then_next_day_at_closure():
    index = pd.date_range("2026-06-01", periods=72, freq="h", tz="Europe/Warsaw")
    gates = day_ahead_gates(index, time(12))
    assert list(gates) == [0, 12, 36]
    assert list(gates[0]) == list(range(24))
    assert list(gates[12]) == list(range(24, 48))
    assert list(gates[36]) == list(range(48, 72))


def test_gate_between_steps_uses_next_step():
    index = pd.date_range("2026-06-01", periods=48, freq="h", tz="Europe/Warsaw")
    assert list(day_ahead_gates(index, time(12, 30))) == [0, 13]


def test_committed_trades_settle_and_balance():
    f = run()
    h, m = f["houses"], f["market"]
    assert set(m.stage) == {"day_ahead", "intraday"}
    assert (h.committed_kwh != 0).any()
    bought = np.where(h.order_side == "buy", h.filled_kwh, 0.0)
    sold = np.where(h.order_side == "sell", h.filled_kwh, 0.0)
    physical = h.load_kwh - h.pv_kwh + h.curtailed_kwh + h.battery_flow_kwh
    rhs = h.committed_kwh + bought + h.grid_import_kwh - sold - h.grid_export_kwh
    assert np.allclose(physical, rhs, atol=1e-9)
    assert (h.grid_import_kwh >= -1e-12).all() and (h.grid_export_kwh >= -1e-12).all()
    assert h.day_ahead_paid.sum() == pytest.approx(h.day_ahead_received.sum())
    assert (h.paid >= h.day_ahead_paid - 1e-12).all()


def test_day_ahead_trades_logged_at_delivery():
    f = run()
    t, h = f["trades"], f["houses"]
    da = t[t.stage == "day_ahead"]
    per_step = da.groupby("step").quantity_final.sum()
    buys = h[h.committed_kwh > 0].groupby("step").committed_kwh.sum()
    pd.testing.assert_series_equal(
        per_step[per_step > 0], buys, check_names=False, atol=1e-9
    )


def test_disabled_has_no_commitments():
    f = run("market.day_ahead.enabled=false")
    assert (f["houses"].committed_kwh == 0).all()
    assert set(f["market"].stage) == {"intraday"}


def test_trade_limits_apply_to_day_ahead():
    f = run("network.trade_capacity_factor=0.0", "network.houses_per_bus=1")
    assert (f["houses"].committed_kwh == 0).all()
    da = f["market"][f["market"].stage == "day_ahead"]
    assert da.volume_cut_kwh.sum() > 0


def test_deterministic():
    a, b = run(), run()
    for k in a:
        pd.testing.assert_frame_equal(a[k], b[k])


def test_forecast_noise_changes_commitments():
    a = run("market.day_ahead.forecast_noise_std=0.0")["houses"].committed_kwh
    b = run("market.day_ahead.forecast_noise_std=0.3")["houses"].committed_kwh
    assert not np.allclose(a, b)
