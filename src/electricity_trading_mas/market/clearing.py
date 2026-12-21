"""Orders, trades and periodic double-auction clearing."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

Side = Literal["buy", "sell"]


@dataclass(frozen=True)
class Order:
    """A house's bid or ask for the step, in kWh and price per kWh."""

    house_id: int
    side: Side
    price: float
    quantity: float


@dataclass(frozen=True)
class Trade:
    """Energy from ``seller`` to ``buyer``; prices may differ under McAfee."""

    seller: int
    buyer: int
    quantity: float
    buyer_price: float
    seller_price: float


@dataclass(frozen=True)
class Fill:
    """A house's total matched quantity and its quantity-weighted price."""

    house_id: int
    side: Side
    quantity: float
    price: float


Match = tuple[int, int, float]  # bid index, ask index, quantity


def _walk(bids: Sequence[Order], asks: Sequence[Order]) -> list[Match]:
    """Pair bids and asks in priority order while the bid is at least the ask."""
    out: list[Match] = []
    i = j = 0
    left_b = bids[0].quantity if bids else 0.0
    left_a = asks[0].quantity if asks else 0.0
    while i < len(bids) and j < len(asks) and bids[i].price >= asks[j].price:
        q = min(left_b, left_a)
        out.append((i, j, q))
        left_b -= q
        left_a -= q
        if left_b <= 0:
            i += 1
            left_b = bids[i].quantity if i < len(bids) else 0.0
        if left_a <= 0:
            j += 1
            left_a = asks[j].quantity if j < len(asks) else 0.0
    return out


def _ration(orders: Sequence[Order], volume: float) -> list[Order]:
    """Keep orders in priority order up to ``volume`` in total."""
    out = []
    for o in orders:
        q = min(o.quantity, volume)
        if q <= 0:
            break
        out.append(Order(o.house_id, o.side, o.price, q))
        volume -= q
    return out


def _trades(
    bids: Sequence[Order],
    asks: Sequence[Order],
    buyer_price: float,
    seller_price: float,
) -> list[Trade]:
    return [
        Trade(asks[j].house_id, bids[i].house_id, q, buyer_price, seller_price)
        for i, j, q in _walk(bids, asks)
    ]


def clear(
    orders: Sequence[Order], mechanism: str, price_rule: str, k: float
) -> list[Trade]:
    """Clear one round; trades come in price-priority order.

    ``midpoint``: everyone trades at ``k*bid + (1-k)*ask`` of the last matched
    pair. ``mcafee``: the price between the first unmatched bid and ask if it
    fits, else the last matched pair is dropped, buyers pay its bid, sellers
    get its ask and the longer side is rationed (Huang et al. 2002).
    """
    if mechanism == "grid_only":
        return []
    valid = [o for o in orders if o.quantity > 0]
    bids = sorted(
        (o for o in valid if o.side == "buy"), key=lambda o: (-o.price, o.house_id)
    )
    asks = sorted(
        (o for o in valid if o.side == "sell"), key=lambda o: (o.price, o.house_id)
    )
    matches = _walk(bids, asks)
    if not matches:
        return []
    kb, ka, _ = matches[-1]
    bid, ask = bids[kb].price, asks[ka].price
    if price_rule == "midpoint":
        p = k * bid + (1 - k) * ask
        return _trades(bids, asks, p, p)
    if kb + 1 < len(bids) and ka + 1 < len(asks):
        p0 = (bids[kb + 1].price + asks[ka + 1].price) / 2
        if ask <= p0 <= bid:
            return _trades(bids, asks, p0, p0)
    volume = min(sum(o.quantity for o in bids[:kb]), sum(o.quantity for o in asks[:ka]))
    return _trades(_ration(bids[:kb], volume), _ration(asks[:ka], volume), bid, ask)


def fills_from_trades(trades: Sequence[Trade]) -> dict[int, Fill]:
    """Sum each house's trades into one fill; zero-quantity trades are skipped."""
    side: dict[int, Side] = {}
    qty: dict[int, float] = {}
    money: dict[int, float] = {}
    for t in trades:
        if t.quantity <= 0:
            continue
        legs: tuple[tuple[int, Side, float], ...] = (
            (t.buyer, "buy", t.buyer_price),
            (t.seller, "sell", t.seller_price),
        )
        for hid, s, price in legs:
            side[hid] = s
            qty[hid] = qty.get(hid, 0.0) + t.quantity
            money[hid] = money.get(hid, 0.0) + t.quantity * price
    return {h: Fill(h, side[h], qty[h], money[h] / qty[h]) for h in side}


def average_price(trades: Sequence[Trade], attr: str) -> float | None:
    """Quantity-weighted ``buyer_price`` or ``seller_price``; ``None`` if no volume."""
    volume = sum(t.quantity for t in trades)
    if volume <= 0:
        return None
    return sum(t.quantity * getattr(t, attr) for t in trades) / volume
