from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from electricity_trading_mas.market.clearing import Fill
from electricity_trading_mas.strategies import (
    DayAheadObservation,
    Observation,
    StepResult,
    make_strategy,
)

SELL = Observation(
    step=0,
    timestamp=pd.Timestamp("2026-06-01 12:00", tz="Europe/Warsaw"),
    house_id=3,
    house_type="pv",
    step_hours=0.25,
    load_kwh=0.2,
    pv_kwh=0.5,
    soc_kwh=None,
    battery=None,
    net_kwh=-0.3,
    committed_kwh=0.0,
    retail_price=0.3,
    feed_in_price=0.1,
    last_buyer_price=None,
    last_seller_price=None,
    last_volume_kwh=0.0,
    line_loading=0.0,
    balance=0.0,
)
BUY = replace(SELL, net_kwh=0.4)
NAMES = ["truthful", "greedy", "adaptive", "q_learning", "roth_erev"]


def make(name, **params):
    return make_strategy(name, params, np.random.default_rng(0))


def result(order, filled, price):
    fill = Fill(order.house_id, order.side, filled, price) if filled else None
    return StepResult(0, fill, None, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, None)


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("obs", [SELL, BUY])
def test_order_matches_residual_and_bounds(name, obs):
    s = make(name)
    for step in range(30):
        o = s.decide(replace(obs, step=step)).order
        assert o.side == ("buy" if obs.net_kwh > 0 else "sell")
        assert o.quantity == pytest.approx(abs(obs.net_kwh))
        assert obs.feed_in_price - 1e-12 <= o.price <= obs.retail_price + 1e-12
        s.on_result(result(o, o.quantity / 2, o.price))


@pytest.mark.parametrize("name", NAMES)
def test_no_order_without_residual(name):
    assert make(name).decide(replace(SELL, net_kwh=0.0)).order is None


@pytest.mark.parametrize("name", NAMES)
def test_day_ahead_one_order_per_step(name):
    n = 4
    obs = DayAheadObservation(
        house_id=3,
        house_type="pv",
        step_hours=0.25,
        steps=np.arange(n),
        timestamps=pd.date_range("2026-06-02", periods=n, freq="6h", tz="UTC"),
        load_kwh=np.ones(n),
        pv_kwh=np.zeros(n),
        net_kwh=np.array([0.5, -0.5, 0.0, 0.2]),
        retail_price=np.full(n, 0.3),
        feed_in_price=np.full(n, 0.1),
        soc_kwh=None,
        battery=None,
        balance=0.0,
    )
    orders = make(name).decide_day_ahead(obs)
    assert [o.side if o else None for o in orders] == ["buy", "sell", None, "buy"]
    assert all(0.1 <= o.price <= 0.3 for o in orders if o)


def test_truthful_prices():
    assert make("truthful").decide(SELL).order.price == pytest.approx(0.1)
    assert make("truthful").decide(BUY).order.price == pytest.approx(0.3)


def test_greedy_margin():
    assert make("greedy", margin=0.25).decide(SELL).order.price == pytest.approx(0.15)
    assert make("greedy", margin=0.25).decide(BUY).order.price == pytest.approx(0.25)


def test_adaptive_seller_lowers_price_when_unfilled():
    s = make("adaptive")
    first = s.decide(SELL).order.price
    for _ in range(10):
        o = s.decide(SELL).order
        s.on_result(result(o, 0.0, o.price))
    assert s.decide(SELL).order.price < first


def test_adaptive_buyer_lowers_bid_when_filled_above_market():
    s = make("adaptive")
    first = s.decide(BUY).order.price
    for _ in range(10):
        o = s.decide(replace(BUY, last_buyer_price=0.15)).order
        s.on_result(result(o, o.quantity, 0.15))
    assert s.decide(replace(BUY, last_buyer_price=0.15)).order.price < first


@pytest.mark.parametrize("name", ["q_learning", "roth_erev"])
def test_learner_prefers_rewarded_price(name):
    # Only truthful-priced sellers get filled: a learner should end near margin 0.
    s = make(name, epsilon=0.2)
    for _ in range(3000):
        o = s.decide(SELL).order
        filled = o.price <= 0.1 + 1e-9
        s.on_result(result(o, o.quantity if filled else 0.0, 0.2))
    s.learning = False
    assert s.decide(SELL).order.price == pytest.approx(0.1)


@pytest.mark.parametrize("name", ["q_learning", "roth_erev"])
def test_frozen_learner_does_not_change(name):
    s = make(name)
    s.learning = False
    prices = set()
    for _ in range(50):
        o = s.decide(SELL).order
        prices.add(o.price)
        s.on_result(result(o, o.quantity, 0.2))
    assert len(prices) == 1
