"""Clearing time by number of orders: ``uv run python experiments/bench_clearing.py``.

Writes ``results/bench_clearing/clearing.csv`` (one row per mechanism, size, repeat).
"""

import time
from pathlib import Path

import numpy as np
import pandas as pd

from electricity_trading_mas.market.clearing import Order, clear
from electricity_trading_mas.market.order_book import continuous_clear

SIZES = [10, 20, 30, 50, 100, 200, 500]
REPEATS = 30


def orders(n: int, rng: np.random.Generator) -> list[Order]:
    """Random book of ``n`` orders around the tariff range."""
    side = rng.random(n) < 0.5
    price = rng.uniform(0.08, 0.30, n)
    qty = rng.uniform(0.05, 1.0, n)
    return [
        Order(i, "buy" if s else "sell", float(p), float(q))
        for i, (s, p, q) in enumerate(zip(side, price, qty, strict=True))
    ]


MECHANISMS = {
    "double_auction": lambda o, rng: clear(o, "double_auction", "midpoint", 0.5),
    "mcafee": lambda o, rng: clear(o, "double_auction", "mcafee", 0.5),
    "continuous": lambda o, rng: continuous_clear(o, 0.5, rng),
}

rng = np.random.default_rng(0)
rows = []
for n in SIZES:
    for r in range(REPEATS):
        book = orders(n, rng)
        for name, fn in MECHANISMS.items():
            start = time.perf_counter()
            fn(book, rng)
            rows.append({"mechanism": name, "orders": n, "repeat": r,
                         "seconds": time.perf_counter() - start})  # fmt: skip
out = Path("results/bench_clearing")
out.mkdir(parents=True, exist_ok=True)
pd.DataFrame(rows).to_csv(out / "clearing.csv", index=False)
print(out / "clearing.csv")
