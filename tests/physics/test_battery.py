import numpy as np
import pytest

from electricity_trading_mas.physics.battery import (
    BatteryParams,
    battery_flow,
    next_soc,
)

P = BatteryParams(10, 5, 0.95, 0.95, 0.1, 1.0)


def test_charges_surplus_up_to_power():
    assert battery_flow(P, 5, -4, 0.25, "self_consumption") == pytest.approx(1.25)


def test_charge_stops_at_soc_max():
    f = battery_flow(P, 9.9, -4, 1, "self_consumption")
    assert next_soc(P, 9.9, f, 1) == pytest.approx(10)


def test_discharge_stops_at_soc_min():
    f = battery_flow(P, 1.2, 4, 1, "self_consumption")
    assert next_soc(P, 1.2, f, 1) == pytest.approx(1.0)


def test_discharge_covers_deficit_only():
    assert battery_flow(P, 5, 0.5, 1, "self_consumption") == pytest.approx(-0.5)


def test_idle_rule():
    assert battery_flow(P, 5, -4, 1, "idle") == 0


def test_setpoint_overrides_and_is_clipped():
    # charges despite a deficit, capped at power
    assert battery_flow(
        P, 5, 2, 1, "self_consumption", setpoint_kw=10
    ) == pytest.approx(5)


def test_negative_setpoint_discharges():
    assert battery_flow(P, 5, -2, 0.5, "idle", setpoint_kw=-2) == pytest.approx(-1)


def test_soc_stays_in_bounds_random():
    rng = np.random.default_rng(0)
    for _ in range(1000):
        soc = rng.uniform(1, 10)
        sp = rng.uniform(-8, 8) if rng.random() < 0.5 else None
        f = battery_flow(
            P, soc, rng.uniform(-8, 8), rng.uniform(0.25, 1), "self_consumption", sp
        )
        assert 1 - 1e-9 <= next_soc(P, soc, f, 1) <= 10 + 1e-9


def test_self_discharge_per_hour():
    p = BatteryParams(10, 5, 1.0, 1.0, 0.1, 1.0, self_discharge_per_hour=0.01)
    assert next_soc(p, 5.0, 0.0, step_hours=2) == pytest.approx(5.0 * 0.98)
    assert next_soc(p, 1.0, 0.0, step_hours=2) == pytest.approx(
        1.0
    )  # not below soc_min
    assert next_soc(P, 5.0, 0.0, step_hours=2) == 5.0
