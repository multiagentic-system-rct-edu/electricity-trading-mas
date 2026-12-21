import math

import pandas as pd
import pytest

from electricity_trading_mas.analytics.metrics import (
    house_metrics,
    learning_curve,
    run_metrics,
)


def frames(cost_shift=0.0):
    # Two steps, two houses: house 0 sells 1 kWh to house 1 at 0.2 in step 0.
    ts = pd.date_range("2026-06-01", periods=2, freq="h", tz="UTC")
    houses = pd.DataFrame({
        "step": [0, 0, 1, 1],
        "timestamp": [ts[0], ts[0], ts[1], ts[1]],
        "house_id": [0, 1, 0, 1],
        "house_type": ["pv", "consumer", "pv", "consumer"],
        "strategy": ["truthful", "greedy", "truthful", "greedy"],
        "load_kwh": [1.0, 2.0, 1.0, 2.0],
        "curtailed_kwh": [0.0, 0.0, 0.5, 0.0],
        "order_side": ["sell", "buy", None, "buy"],
        "filled_kwh": [1.0, 1.0, 0.0, 0.0],
        "fill_price": [0.2, 0.2, None, None],
        "committed_kwh": [0.0, 0.0, 0.0, 0.0],
        "day_ahead_paid": [0.0, 0.0, 0.0, 0.0],
        "day_ahead_received": [0.0, 0.0, 0.0, 0.0],
        "grid_import_kwh": [0.0, 1.0, 1.0, 2.0],
        "grid_export_kwh": [0.0, 0.0, 0.0, 0.0],
        "paid": [0.0, 0.5 + cost_shift, 0.3, 0.6],
        "received": [0.2, 0.0, 0.0, 0.0],
    })  # fmt: skip
    market = pd.DataFrame({
        "step": [0, 1],
        "stage": ["intraday", "intraday"],
        "retail_price": [0.3, 0.3],
        "feed_in_price": [0.1, 0.1],
        "buyer_price": [0.2, None],
        "volume_kwh": [1.0, 0.0],
        "volume_cut_kwh": [0.25, 0.0],
    })  # fmt: skip
    lines = pd.DataFrame({
        "step": [0, 0, 1, 1],
        "line": ["a", "b", "a", "b"],
        "flow_kwh": [1.0, -2.5, 2.0, 1.0],
        "capacity_kw": [2.0, 2.0, 2.0, math.inf],
    })  # fmt: skip
    trades = pd.DataFrame({
        "step": [0],
        "stage": ["intraday"],
        "seller": [0],
        "buyer": [1],
        "quantity_final": [1.0],
    })  # fmt: skip
    return {"houses": houses, "market": market, "lines": lines, "trades": trades}


def test_run_metrics():
    m = run_metrics(frames(), step_hours=1.0)
    assert m["net_cost"] == pytest.approx(1.2)
    assert m["welfare"] == pytest.approx(0.2)
    assert m["local_volume_kwh"] == pytest.approx(1.0)
    assert m["self_sufficiency"] == pytest.approx(1 - 4 / 6)
    assert m["grid_import_kwh"] == pytest.approx(4.0)
    assert m["peak_import_kwh"] == pytest.approx(3.0)
    assert m["overload_steps"] == 2  # step 0 above, step 1 at capacity
    assert m["curtailed_kwh"] == pytest.approx(0.5)
    assert m["trade_cut_kwh"] == pytest.approx(0.25)
    assert m["price_mean"] == pytest.approx(0.2)
    assert m["price_std"] == pytest.approx(0.0)
    assert math.isnan(m["savings"])


def test_savings_against_baseline():
    base = frames(cost_shift=0.3)
    m = run_metrics(frames(), step_hours=1.0, baseline=base)
    assert m["savings"] == pytest.approx(0.3 / 1.5)


def test_house_metrics():
    h = house_metrics(frames(), baseline=frames(cost_shift=0.3)).set_index("house_id")
    assert h.loc[0, "net_cost"] == pytest.approx(0.1)
    assert h.loc[1, "savings"] == pytest.approx(0.3)
    assert h.loc[0, "local_gain"] == pytest.approx(0.1)
    assert h.loc[1, "local_gain"] == pytest.approx(0.1)
    assert h.loc[1, "strategy"] == "greedy"


def test_learning_curve_per_day_and_strategy():
    c = learning_curve(frames())
    assert list(c.columns) == ["day", "strategy", "local_gain"]
    assert c.set_index("strategy").local_gain.to_dict() == pytest.approx(
        {"truthful": 0.1, "greedy": 0.1}
    )
