"""Дом: профили, батарея, бюджет."""
from __future__ import annotations

from typing import Literal

import numpy as np

from energy_sim.physics.battery import Battery
from energy_sim.physics.models import (BatteryDecision, GridPrices, HouseSnapshot, HouseState,
                                       StepResult, Trade)


class House:
    def __init__(self, house_id: int, house_type: str, generation_profile: np.ndarray,
                 consumption_profile: np.ndarray, battery: Battery | None, budget: float,
                 import_limit_kw: float, export_limit_kw: float, dt_hours: float = 1.0) -> None:
        self.id = house_id
        self.type = house_type
        self.generation_profile = generation_profile
        self.consumption_profile = consumption_profile
        self.battery = battery
        self.budget = budget
        self.import_limit_kw = import_limit_kw
        self.export_limit_kw = export_limit_kw
        self.dt_hours = dt_hours
        self.cumulative_revenue = 0.0
        self.revenue_step = 0.0
        self.generation_kw = 0.0
        self.consumption_kw = 0.0

    def step_environment(self, step: int) -> None:
        self.generation_kw = float(self.generation_profile[step])
        self.consumption_kw = float(self.consumption_profile[step])
        self.revenue_step = 0.0

    def state(self, step: int, grid_prices: GridPrices) -> HouseState:
        return HouseState(
            house_id=self.id, house_type=self.type, step=step,
            hour_of_day=(step * self.dt_hours) % 24.0, generation_kw=self.generation_kw,
            consumption_kw=self.consumption_kw,
            battery=self.battery.state() if self.battery else None,
            budget=self.budget, grid_prices=grid_prices,
            import_limit_kw=self.import_limit_kw, export_limit_kw=self.export_limit_kw)

    def apply_battery(self, decision: BatteryDecision) -> tuple[float, float]:
        """Применить решение; вернуть фактические (charge, discharge).

        Одновременные заряд и разряд сворачиваются в нетто-мощность.
        """
        if self.battery is None:
            return 0.0, 0.0
        net = max(decision.charge_kw, 0.0) - max(decision.discharge_kw, 0.0)
        if net >= 0:
            return self.battery.apply_charge(net, self.dt_hours), 0.0
        return 0.0, self.battery.apply_discharge(-net, self.dt_hours)

    def end_of_step(self) -> None:
        """Саморазряд батареи (после всех операций шага)."""
        if self.battery is not None:
            self.battery.apply_self_discharge(self.dt_hours)

    def _book(self, amount: float) -> None:
        self.budget += amount
        self.revenue_step += amount
        self.cumulative_revenue += amount

    def apply_grid_exchange(self, import_kw: float, export_kw: float, prices: GridPrices) -> None:
        self._book(-prices.retail * import_kw * self.dt_hours + prices.feed_in * export_kw * self.dt_hours)

    def apply_trade(self, trade: Trade, role: Literal["buyer", "seller"]) -> None:
        amount = trade.price * trade.volume_kw * self.dt_hours
        self._book(-amount if role == "buyer" else amount)

    def snapshot(self, step_result: StepResult) -> HouseSnapshot:
        i = self.id
        charge, discharge = step_result.battery_applied.get(i, (0.0, 0.0))
        b = self.battery
        return HouseSnapshot(
            house_id=i, house_type=self.type, step=step_result.step,
            generation_kw=self.generation_kw, consumption_kw=self.consumption_kw,
            battery_soc_kwh=b.soc_kwh if b else None,
            battery_capacity_kwh=b.capacity_kwh if b else None,
            battery_charge_kw=charge, battery_discharge_kw=discharge,
            grid_import_kw=step_result.grid_import_kw.get(i, 0.0),
            grid_export_kw=step_result.grid_export_kw.get(i, 0.0),
            local_bought_kw=step_result.local_bought_kw.get(i, 0.0),
            local_sold_kw=step_result.local_sold_kw.get(i, 0.0),
            budget=self.budget, revenue_step=self.revenue_step,
            cumulative_revenue=self.cumulative_revenue,
            curtailed_kw=step_result.spilled_kw.get(i, 0.0))
