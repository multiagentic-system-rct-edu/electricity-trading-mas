"""Battery flow within power, efficiency and state-of-charge limits."""

from dataclasses import dataclass


@dataclass(frozen=True)
class BatteryParams:
    """Battery limits; ``soc_min`` and ``soc_max`` are fractions of capacity."""

    capacity_kwh: float
    power_kw: float
    charge_efficiency: float
    discharge_efficiency: float
    soc_min: float
    soc_max: float
    self_discharge_per_hour: float = 0.0


def battery_flow(
    p: BatteryParams,
    soc_kwh: float,
    net_kwh: float,
    step_hours: float,
    rule: str,
    setpoint_kw: float | None = None,
) -> float:
    """Return house-side battery energy for the step: + charging, - discharging.

    ``net_kwh`` is load minus PV (+ deficit). A setpoint in kW (+ charging)
    replaces the rule; ``self_consumption`` stores surplus and covers deficit.
    """
    if setpoint_kw is not None:
        want = setpoint_kw * step_hours
    elif rule == "self_consumption":
        want = -net_kwh
    else:
        want = 0.0
    limit = p.power_kw * step_hours
    if want > 0:
        room = max(p.soc_max * p.capacity_kwh - soc_kwh, 0.0) / p.charge_efficiency
        return min(want, limit, room)
    avail = max(soc_kwh - p.soc_min * p.capacity_kwh, 0.0) * p.discharge_efficiency
    return -min(-want, limit, avail)


def next_soc(
    p: BatteryParams, soc_kwh: float, flow_kwh: float, step_hours: float
) -> float:
    """Return the state of charge after a house-side flow and self-discharge.

    Self-discharge does not take the charge below ``soc_min``.
    """
    if flow_kwh >= 0:
        soc = soc_kwh + flow_kwh * p.charge_efficiency
    else:
        soc = soc_kwh + flow_kwh / p.discharge_efficiency
    lost = soc * p.self_discharge_per_hour * step_hours
    return max(soc - lost, min(soc, p.soc_min * p.capacity_kwh))
