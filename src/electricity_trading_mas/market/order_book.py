"""Continuous double auction: an order book that trades on every arrival."""

from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from electricity_trading_mas.market.clearing import Order, Trade


class OrderBook:
    """Resting bids and asks in price-time priority.

    An incoming order trades against the best resting orders while prices
    cross; each pair trades at ``k*bid + (1-k)*ask``. The rest of it rests.
    """

    def __init__(self, k: float) -> None:
        self.k = k
        self.bids: list[Order] = []
        self.asks: list[Order] = []

    def submit(self, order: Order) -> list[Trade]:
        """Match ``order`` against the book and return the trades."""
        buy = order.side == "buy"
        book = self.asks if buy else self.bids
        trades = []
        left = order.quantity
        while left > 0 and book:
            best = book[0]
            bid, ask = (order, best) if buy else (best, order)
            if bid.price < ask.price:
                break
            q = min(left, best.quantity)
            p = self.k * bid.price + (1 - self.k) * ask.price
            trades.append(Trade(ask.house_id, bid.house_id, q, p, p))
            left -= q
            if q < best.quantity:
                book[0] = replace(best, quantity=best.quantity - q)
            else:
                book.pop(0)
        if left > 0:
            self._rest(replace(order, quantity=left))
        return trades

    def _rest(self, order: Order) -> None:
        book, sign = (self.bids, -1) if order.side == "buy" else (self.asks, 1)
        i = 0
        while i < len(book) and sign * book[i].price <= sign * order.price:
            i += 1
        book.insert(i, order)

    def cancel(self, house_id: int) -> bool:
        """Remove the house's resting orders; return whether any were removed."""
        n = len(self.bids) + len(self.asks)
        self.bids = [o for o in self.bids if o.house_id != house_id]
        self.asks = [o for o in self.asks if o.house_id != house_id]
        return len(self.bids) + len(self.asks) < n


def continuous_clear(
    orders: Sequence[Order], k: float, rng: np.random.Generator
) -> list[Trade]:
    """Submit ``orders`` to an empty book in random arrival order."""
    book = OrderBook(k)
    valid = [o for o in orders if o.quantity > 0]
    return [t for i in rng.permutation(len(valid)) for t in book.submit(valid[i])]
