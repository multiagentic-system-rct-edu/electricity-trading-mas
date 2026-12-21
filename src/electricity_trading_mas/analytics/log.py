"""In-memory per-step records, exported as DataFrames or CSV."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pandas as pd

META = ["run_id", "seed", "step", "timestamp"]
COLUMNS: dict[str, list[str]] = {
    "houses": [
        "house_id", "house_type", "strategy", "load_kwh", "pv_kwh", "curtailed_kwh",
        "battery_flow_kwh", "soc_kwh", "order_side", "order_price", "order_quantity",
        "filled_kwh", "fill_price", "committed_kwh", "day_ahead_paid",
        "day_ahead_received", "grid_import_kwh", "grid_export_kwh", "paid",
        "received", "balance", "line_loading",
    ],
    "market": [
        "stage", "mechanism", "retail_price", "feed_in_price", "buyer_price",
        "seller_price", "volume_kwh", "volume_cut_kwh", "n_bids", "n_asks",
        "budget_surplus",
    ],
    "lines": [
        "line", "flow_kwh", "capacity_kw", "curtailed_kwh", "trade_used_kwh",
        "trade_cut_kwh",
    ],
    "trades": [
        "stage", "seller", "buyer", "quantity_cleared", "quantity_final", "buyer_price",
        "seller_price",
    ],
}  # fmt: skip
TABLES = tuple(COLUMNS)


class StepLog:
    """Rows per table for a run; each row also gets run id, seed, step, time."""

    def __init__(self, run_id: str, seed: int) -> None:
        self.run_id = run_id
        self.seed = seed
        self._rows: dict[str, list[dict[str, Any]]] = {t: [] for t in TABLES}
        self._last: dict[str, tuple[int, int]] = {}  # table -> (step, first row)
        self._step = -1

    def add(
        self, table: str, step: int, timestamp: pd.Timestamp, row: Mapping[str, Any]
    ) -> None:
        """Append one row; unknown tables or columns raise ``KeyError``."""
        extra = set(row) - set(COLUMNS[table])
        if extra:
            raise KeyError(f"{table}: unknown columns {sorted(extra)}")
        rows = self._rows[table]
        if self._last.get(table, (None, 0))[0] != step:
            self._last[table] = (step, len(rows))
        self._step = max(self._step, step)
        meta = {"run_id": self.run_id, "seed": self.seed, "step": step}
        rows.append(meta | {"timestamp": timestamp} | dict(row))

    def _frame(self, table: str, rows: list[dict[str, Any]]) -> pd.DataFrame:
        return pd.DataFrame(rows, columns=META + COLUMNS[table])

    def frames(self) -> dict[str, pd.DataFrame]:
        """Return every table as a DataFrame."""
        return {t: self._frame(t, r) for t, r in self._rows.items()}

    def last_step(self) -> dict[str, pd.DataFrame]:
        """Return the rows of the latest step logged in any table."""
        out = {}
        for t, rows in self._rows.items():
            step, start = self._last.get(t, (None, len(rows)))
            out[t] = self._frame(t, rows[start:] if step == self._step else [])
        return out

    def write(self, out_dir: Path) -> None:
        """Write ``<table>.csv`` for each table into ``out_dir``."""
        out_dir.mkdir(parents=True, exist_ok=True)
        for t, df in self.frames().items():
            df.to_csv(out_dir / f"{t}.csv", index=False)
