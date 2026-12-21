import numpy as np
import pytest

from electricity_trading_mas.market.clearing import Order
from electricity_trading_mas.market.order_book import OrderBook, continuous_clear


def test_empty_book_rests_order():
    book = OrderBook(0.5)
    assert book.submit(Order(1, "buy", 0.3, 1.0)) == []
    assert book.bids == [Order(1, "buy", 0.3, 1.0)] and book.asks == []


def test_no_cross_rests_both():
    book = OrderBook(0.5)
    book.submit(Order(1, "buy", 0.2, 1.0))
    assert book.submit(Order(2, "sell", 0.25, 1.0)) == []
    assert len(book.bids) == len(book.asks) == 1


def test_cross_trades_at_pair_price():
    book = OrderBook(0.5)
    book.submit(Order(1, "buy", 0.3, 1.0))
    (t,) = book.submit(Order(2, "sell", 0.1, 1.0))
    assert (t.seller, t.buyer, t.quantity) == (2, 1, 1.0)
    assert t.buyer_price == t.seller_price == pytest.approx(0.2)
    assert book.bids == book.asks == []


def test_k_sets_price_within_pair():
    book = OrderBook(1.0)
    book.submit(Order(1, "sell", 0.1, 1.0))
    (t,) = book.submit(Order(2, "buy", 0.3, 1.0))
    assert t.buyer_price == pytest.approx(0.3)


def test_price_priority():
    book = OrderBook(0.5)
    book.submit(Order(1, "sell", 0.2, 1.0))
    book.submit(Order(2, "sell", 0.1, 1.0))
    (t,) = book.submit(Order(3, "buy", 0.3, 1.0))
    assert t.seller == 2


def test_time_priority_at_equal_price():
    book = OrderBook(0.5)
    book.submit(Order(5, "sell", 0.1, 1.0))
    book.submit(Order(2, "sell", 0.1, 1.0))
    (t,) = book.submit(Order(3, "buy", 0.3, 1.0))
    assert t.seller == 5


def test_partial_fill_rests_remainder():
    book = OrderBook(0.5)
    book.submit(Order(1, "sell", 0.1, 1.0))
    book.submit(Order(2, "sell", 0.15, 1.0))
    trades = book.submit(Order(3, "buy", 0.3, 1.5))
    assert [(t.seller, t.quantity) for t in trades] == [(1, 1.0), (2, 0.5)]
    assert book.asks == [Order(2, "sell", 0.15, 0.5)] and book.bids == []


def test_incoming_remainder_rests():
    book = OrderBook(0.5)
    book.submit(Order(1, "sell", 0.1, 1.0))
    book.submit(Order(3, "buy", 0.3, 2.0))
    assert book.bids == [Order(3, "buy", 0.3, 1.0)]


def test_cancel():
    book = OrderBook(0.5)
    book.submit(Order(1, "buy", 0.2, 1.0))
    assert book.cancel(1) and book.bids == []
    assert not book.cancel(1)


def test_continuous_clear_deterministic_and_in_bounds():
    rng_orders = np.random.default_rng(0)
    orders = [
        Order(i, "buy" if i % 2 else "sell", float(rng_orders.uniform(0.1, 0.3)), 1.0)
        for i in range(20)
    ]
    by_id = {o.house_id: o for o in orders}
    a = continuous_clear(orders, 0.5, np.random.default_rng(1))
    b = continuous_clear(orders, 0.5, np.random.default_rng(1))
    assert a == b and a
    for t in a:
        assert by_id[t.seller].price <= t.buyer_price <= by_id[t.buyer].price
