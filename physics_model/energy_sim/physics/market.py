"""Интерфейс рынка и baseline (только сеть)."""
from __future__ import annotations

from typing import Protocol

from energy_sim.physics.models import Order, Trade


class MarketProtocol(Protocol):
    def clear(self, orders: list[Order], step: int) -> list[Trade]: ...


class GridOnlyMarket:
    """Baseline: локальных сделок нет, весь обмен уходит в сеть через PhysicalModel.apply."""

    def clear(self, orders: list[Order], step: int) -> list[Trade]:
        return []
