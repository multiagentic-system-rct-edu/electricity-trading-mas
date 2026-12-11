import math

import pytest

from energy_sim.config.config import BatteryConfig
from energy_sim.physics.battery import Battery


def make(**kw) -> Battery:
    return Battery(BatteryConfig(**kw))


def test_power_limit_and_efficiency():
    b = make(capacity_kwh=10, power_limit_kw=2, round_trip_efficiency=0.81, initial_soc_frac=0.5,
             self_discharge_per_hour=0.0)
    eta = math.sqrt(0.81)
    assert b.apply_charge(10, 1.0) == pytest.approx(2.0)            # урезано лимитом
    assert b.soc_kwh == pytest.approx(5.0 + 2.0 * eta)
    soc = b.soc_kwh
    assert b.apply_discharge(1.0, 1.0) == pytest.approx(1.0)
    assert b.soc_kwh == pytest.approx(soc - 1.0 / eta)


def test_soc_bounds_respected():
    b = make(capacity_kwh=10, power_limit_kw=50, soc_min_frac=0.1, soc_max_frac=0.9, initial_soc_frac=0.5)
    b.apply_charge(50, 1.0)
    assert b.soc_kwh == pytest.approx(9.0)
    b.apply_discharge(50, 1.0)
    assert b.soc_kwh == pytest.approx(1.0)
    assert b.apply_discharge(5, 1.0) == pytest.approx(0.0)           # пусто


def test_round_trip():
    b = make(round_trip_efficiency=0.9, power_limit_kw=5, initial_soc_frac=0.5, self_discharge_per_hour=0.0)
    soc0 = b.soc_kwh
    c = b.apply_charge(2.0, 1.0)
    d = b.apply_discharge(c * 0.9, 1.0)   # отдать то, что дозволено КПД
    assert b.soc_kwh == pytest.approx(soc0, abs=1e-9)
    assert d == pytest.approx(1.8)


def test_self_discharge():
    b = make(self_discharge_per_hour=0.01, initial_soc_frac=0.5)
    b.apply_self_discharge(2.0)
    assert b.soc_kwh == pytest.approx(5.0 * (1 - 0.02))
    lo, hi = b.soc_bounds
    assert lo <= b.soc_kwh <= hi


def test_simultaneous_charge_discharge_is_netted():
    from energy_sim.physics.models import BatteryDecision
    from conftest import make_config
    from energy_sim.physics.simulation import PhysicalModel
    m = PhysicalModel(make_config(n_houses=5, house_mix={"consumer": 0, "prosumer_no_battery": 0,
                                                         "prosumer_with_battery": 1}))
    m.step_environment()
    h = m.houses[0]
    assert h.apply_battery(BatteryDecision(h.id, 3.0, 1.0)) == (pytest.approx(2.0), 0.0)
