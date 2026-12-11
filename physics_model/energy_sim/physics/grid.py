"""Внешняя сеть и лимиты линий."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from energy_sim.physics.models import GridPrices


class ExternalGrid:
    """Внешняя сеть: фиксированные цены, без лимита мощности (лимиты — на линиях)."""

    def __init__(self, prices: GridPrices) -> None:
        self.prices = prices

    def import_cost(self, kw: float, dt: float) -> float:
        return self.prices.retail * kw * dt

    def export_revenue(self, kw: float, dt: float) -> float:
        return self.prices.feed_in * kw * dt


@dataclass(frozen=True)
class LineLimits:
    house_import_kw: float
    house_export_kw: float
    transformer_kw: float
    overload_rule: Literal["reject", "curtail"] = "curtail"

    def fit(self, requested_kw: float, available_kw: float, rule: str | None = None) -> tuple[float, bool]:
        """Вернуть (фактический объём, флаг перегрузки).

        reject -> 0 при превышении; curtail -> урезать до доступного.
        """
        rule = rule or self.overload_rule
        available = max(available_kw, 0.0)
        if requested_kw <= available + 1e-12:
            return requested_kw, False
        return (0.0 if rule == "reject" else available), True
