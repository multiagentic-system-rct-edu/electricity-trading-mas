"""CSV-логгер: один файл, одна строка на (шаг, дом). Не зависит от PhysicalModel."""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Sequence, TextIO

from energy_sim.physics.models import GridPrices, HouseSnapshot

CSV_COLUMNS: tuple[str, ...] = (
    "step", "house_id", "generation_kw", "consumption_kw", "battery_soc_kwh",
    "battery_charge_kw", "battery_discharge_kw", "grid_import_kw", "grid_export_kw",
    "local_bought_kw", "local_sold_kw", "retail_price", "feed_in_price", "budget",
    "revenue_step", "cumulative_revenue", "curtailed_kw", "overload_flag",
)


def _f(x: float) -> str:
    return f"{x:.6f}"


class CSVLogger:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fh: TextIO | None = open(self.path, "w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._fh, lineterminator="\n")
        self._writer.writerow(CSV_COLUMNS)

    def write_step(self, step: int, snapshots: Sequence[HouseSnapshot], prices: GridPrices,
                   overload_flags: Sequence[int]) -> None:
        if self._fh is None:
            raise ValueError("CSVLogger закрыт")
        for s, flag in zip(snapshots, overload_flags):
            self._writer.writerow([
                step, s.house_id, _f(s.generation_kw), _f(s.consumption_kw),
                "" if s.battery_soc_kwh is None else _f(s.battery_soc_kwh),
                _f(s.battery_charge_kw), _f(s.battery_discharge_kw),
                _f(s.grid_import_kw), _f(s.grid_export_kw),
                _f(s.local_bought_kw), _f(s.local_sold_kw),
                _f(prices.retail), _f(prices.feed_in), _f(s.budget),
                _f(s.revenue_step), _f(s.cumulative_revenue), _f(s.curtailed_kw), int(flag)])

    def close(self) -> None:
        if self._fh is not None:
            self._fh.close()
            self._fh = None

    def __enter__(self) -> "CSVLogger":
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
