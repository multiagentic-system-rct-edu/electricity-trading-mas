"""Интерфейсные dataclass'ы физической модели (контракт для рынка/агентов/аналитики)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal


@dataclass(frozen=True)
class GridPrices:
    retail: float    # цена покупки у сети, за кВт·ч
    feed_in: float   # цена продажи в сеть, за кВт·ч


@dataclass(frozen=True)
class BatteryState:
    soc_kwh: float
    capacity_kwh: float
    power_limit_kw: float
    efficiency: float   # односторонний КПД η = sqrt(round_trip)


@dataclass(frozen=True)
class HouseState:
    house_id: int
    step: int
    generation_kw: float
    consumption_kw: float
    battery: BatteryState | None
    budget: float
    grid_prices: GridPrices
    import_limit_kw: float
    export_limit_kw: float


@dataclass(frozen=True)
class Order:
    order_id: str
    house_id: int
    side: Literal["buy", "sell"]
    price: float
    volume_kw: float
    step: int


@dataclass(frozen=True)
class Trade:
    trade_id: str
    buyer_id: int | None     # None = внешняя сеть
    seller_id: int | None    # None = внешняя сеть
    price: float
    volume_kw: float
    step: int


@dataclass(frozen=True)
class BatteryDecision:
    house_id: int
    charge_kw: float
    discharge_kw: float


@dataclass
class StepResult:
    step: int
    actual_trades: list[Trade]
    curtailed_kw: float                      # суммарно: сброшенная генерация + недоданная нагрузка
    overload_flags: list[int]                # 0/1 на дом, в порядке домов
    grid_import_kw: dict[int, float]
    grid_export_kw: dict[int, float]
    local_bought_kw: dict[int, float]
    local_sold_kw: dict[int, float]
    battery_applied: dict[int, tuple[float, float]]   # (charge, discharge) фактически
    states_after: list[HouseState]
    # --- расширения (необязательные для потребителей) ---
    spilled_kw: dict[int, float] = field(default_factory=dict)   # сброшенная генерация (экспорт упёрся в лимит)
    shed_kw: dict[int, float] = field(default_factory=dict)      # недоданная нагрузка (импорт упёрся в лимит)
    rejected_trades: list[Trade] = field(default_factory=list)
    transformer_overload: bool = False


@dataclass(frozen=True)
class HouseSnapshot:
    """Снапшот для визуализации — то, что видно при клике на дом."""
    house_id: int
    house_type: str
    step: int
    generation_kw: float
    consumption_kw: float
    battery_soc_kwh: float | None
    battery_capacity_kwh: float | None
    battery_charge_kw: float
    battery_discharge_kw: float
    grid_import_kw: float
    grid_export_kw: float
    local_bought_kw: float
    local_sold_kw: float
    budget: float
    revenue_step: float          # заработал/потратил за шаг
    cumulative_revenue: float    # накопленный баланс за прогон
    curtailed_kw: float
