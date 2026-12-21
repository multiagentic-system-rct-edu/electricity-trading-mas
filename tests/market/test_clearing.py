import numpy as np
import pytest

from electricity_trading_mas.market.clearing import (
    Fill,
    Order,
    Trade,
    clear,
    fills_from_trades,
)

B = [Order(1, "buy", 0.30, 2), Order(2, "buy", 0.25, 1), Order(3, "buy", 0.15, 1)]
S = [Order(4, "sell", 0.10, 1), Order(5, "sell", 0.20, 2), Order(6, "sell", 0.28, 1)]


def pairs(trades):
    return [(t.seller, t.buyer, t.quantity) for t in trades]


def test_grid_only_no_trades():
    assert clear(B + S, "grid_only", "midpoint", 0.5) == []


def test_midpoint_case():
    t = clear(B + S, "double_auction", "midpoint", 0.5)
    assert pairs(t) == [(4, 1, 1), (5, 1, 1), (5, 2, 1)]
    assert all(x.buyer_price == x.seller_price == pytest.approx(0.225) for x in t)


def test_midpoint_k_one_is_bid_price():
    t = clear(B + S, "double_auction", "midpoint", 1.0)
    assert all(x.buyer_price == pytest.approx(0.25) for x in t)


def test_mcafee_no_reduction():
    t = clear(B + S, "double_auction", "mcafee", 0.5)  # p0 = (.15+.28)/2 in [.20, .25]
    assert sum(x.quantity for x in t) == 3
    assert all(x.buyer_price == x.seller_price == pytest.approx(0.215) for x in t)


def test_mcafee_reduction_without_next_orders():
    orders = [
        Order(1, "buy", 0.30, 1),
        Order(2, "buy", 0.25, 1),
        Order(3, "sell", 0.10, 1),
        Order(4, "sell", 0.20, 1),
    ]
    t = clear(orders, "double_auction", "mcafee", 0.5)
    assert [
        (x.seller, x.buyer, x.quantity, x.buyer_price, x.seller_price) for x in t
    ] == [(3, 1, 1, 0.25, 0.20)]


def test_mcafee_reduction_rations_long_side():
    orders = [
        Order(1, "buy", 0.30, 3),
        Order(2, "buy", 0.25, 1),
        Order(3, "sell", 0.10, 1),
        Order(4, "sell", 0.12, 1),
        Order(5, "sell", 0.20, 2),
    ]
    assert pairs(clear(orders, "double_auction", "mcafee", 0.5)) == [
        (3, 1, 1),
        (4, 1, 1),
    ]


@pytest.mark.parametrize("rule", ["midpoint", "mcafee"])
def test_no_cross_or_one_sided_returns_empty(rule):
    assert clear(B, "double_auction", rule, 0.5) == []
    assert clear(S, "double_auction", rule, 0.5) == []
    assert clear([], "double_auction", rule, 0.5) == []
    no_cross = [Order(1, "buy", 0.1, 1), Order(2, "sell", 0.2, 1)]
    assert clear(no_cross, "double_auction", rule, 0.5) == []


@pytest.mark.parametrize("rule", ["midpoint", "mcafee"])
def test_individually_rational_random(rule):
    rng = np.random.default_rng(0)
    for _ in range(500):
        n = int(rng.integers(1, 8))
        orders = [
            Order(
                i,
                "buy" if rng.random() < 0.5 else "sell",
                float(rng.uniform(0.05, 0.4)),
                float(rng.uniform(0.1, 3)),
            )
            for i in range(n)
        ]
        price = {o.house_id: o.price for o in orders}
        qty = {o.house_id: o.quantity for o in orders}
        trades = clear(orders, "double_auction", rule, 0.5)
        for t in trades:
            assert t.quantity > 0
            assert t.buyer_price <= price[t.buyer] + 1e-12
            assert t.seller_price >= price[t.seller] - 1e-12
            assert t.buyer_price >= t.seller_price - 1e-12
        for hid, f in fills_from_trades(trades).items():
            assert f.quantity <= qty[hid] + 1e-9


def test_ties_broken_by_house_id():
    orders = [
        Order(7, "buy", 0.3, 1),
        Order(2, "buy", 0.3, 1),
        Order(5, "sell", 0.1, 1),
    ]
    assert pairs(clear(orders, "double_auction", "midpoint", 0.5)) == [(5, 2, 1)]


def test_fills_from_trades():
    trades = [
        Trade(5, 1, 1, 0.2, 0.2),
        Trade(6, 1, 1, 0.3, 0.3),
        Trade(6, 2, 0, 0.3, 0.3),
    ]
    f = fills_from_trades(trades)
    assert f[1] == Fill(1, "buy", 2, pytest.approx(0.25))
    assert f[6] == Fill(6, "sell", 1, 0.3)
    assert 2 not in f
