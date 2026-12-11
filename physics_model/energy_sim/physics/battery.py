"""Модель батареи: лимит мощности, КПД, границы SoC, саморазряд."""
from __future__ import annotations

import math

from energy_sim.config.config import BatteryConfig
from energy_sim.physics.models import BatteryState


class Battery:
    """Мощности на интерфейсе — «со стороны дома» (то, что видит баланс дома).

    Заряд kW кладёт в накопитель kW*η*dt, разряд kW забирает из накопителя kW*dt/η,
    где η = sqrt(round_trip_efficiency).
    """

    def __init__(self, cfg: BatteryConfig) -> None:
        self.capacity_kwh = cfg.capacity_kwh
        self.power_limit_kw = cfg.power_limit_kw
        self.eta = math.sqrt(cfg.round_trip_efficiency)
        self.self_discharge = cfg.self_discharge_per_hour
        self.soc_min_kwh = cfg.soc_min_frac * cfg.capacity_kwh
        self.soc_max_kwh = cfg.soc_max_frac * cfg.capacity_kwh
        self.soc_kwh = cfg.initial_soc_frac * cfg.capacity_kwh

    @property
    def soc_bounds(self) -> tuple[float, float]:
        return self.soc_min_kwh, self.soc_max_kwh

    def _clamp(self) -> None:
        self.soc_kwh = min(max(self.soc_kwh, self.soc_min_kwh), self.soc_max_kwh)

    def apply_charge(self, kw: float, dt: float) -> float:
        """Зарядить; вернуть фактическую мощность (кВт, со стороны дома)."""
        kw = min(max(kw, 0.0), self.power_limit_kw)
        room_kw = max(self.soc_max_kwh - self.soc_kwh, 0.0) / (self.eta * dt)
        actual = min(kw, room_kw)
        self.soc_kwh += actual * self.eta * dt
        self._clamp()
        return actual

    def apply_discharge(self, kw: float, dt: float) -> float:
        """Разрядить; вернуть фактическую мощность (кВт, в сторону дома)."""
        kw = min(max(kw, 0.0), self.power_limit_kw)
        avail_kw = max(self.soc_kwh - self.soc_min_kwh, 0.0) * self.eta / dt
        actual = min(kw, avail_kw)
        self.soc_kwh -= actual * dt / self.eta
        self._clamp()
        return actual

    def apply_self_discharge(self, dt: float) -> None:
        """soc *= (1 - self_discharge*dt); не ниже soc_min (жёсткий пол)."""
        self.soc_kwh *= (1.0 - self.self_discharge * dt)
        self._clamp()

    def state(self) -> BatteryState:
        return BatteryState(self.soc_kwh, self.capacity_kwh, self.power_limit_kw, self.eta)
