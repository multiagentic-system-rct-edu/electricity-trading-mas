from collections import Counter

import numpy as np

from electricity_trading_mas.config import (
    BatteryConfig,
    ExplicitHouse,
    HousesConfig,
    HouseTypeConfig,
    LoadConfig,
    PVConfig,
)
from electricity_trading_mas.physics.houses import build_house_specs


def specs(seed=0, **kw):
    return build_house_specs(HousesConfig(**kw), np.random.default_rng(seed))


def test_type_counts_largest_remainder():
    s = specs(count=7)
    assert Counter(h.type for h in s) == {"consumer": 3, "pv": 2, "pv_battery": 2}
    assert [h.id for h in s] == list(range(7))


def test_remainder_ties_go_to_type_order():
    types = [
        HouseTypeConfig(type="consumer", share=0.5),
        HouseTypeConfig(type="pv", share=0.5, pv=PVConfig()),
    ]
    assert Counter(h.type for h in specs(count=3, types=types)) == {
        "consumer": 2,
        "pv": 1,
    }


def test_types_shuffled_by_seed():
    order = lambda seed: [h.type for h in specs(seed, count=20)]  # noqa: E731
    assert order(1) == order(1)
    assert order(1) != order(2)


def test_explicit_house_replaces_generated():
    load = LoadConfig(annual_kwh=1234.0)
    s = specs(count=5, explicit=[ExplicitHouse(id=3, type="consumer", load=load)])
    assert s[3].type == "consumer" and s[3].annual_kwh == 1234.0
    assert s[3].pv is None and s[3].battery is None


def test_ranges_sampled_within_bounds():
    s = specs(count=30)
    assert all(3 <= h.pv.kwp <= 8 for h in s if h.pv)
    assert all(5 <= h.battery.capacity_kwh <= 13.5 for h in s if h.battery)
    assert all(2500 <= h.annual_kwh <= 5000 for h in s)


def test_battery_initial_soc_and_rule():
    b = BatteryConfig(capacity_kwh=10.0, soc_initial=0.4, rule="idle")
    types = [HouseTypeConfig(type="pv_battery", share=1.0, pv=PVConfig(), battery=b)]
    h = specs(count=1, types=types)[0]
    assert h.soc_initial_kwh == 4.0 and h.battery_rule == "idle"
    assert h.battery.soc_min == 0.1


def test_consumer_has_no_pv_or_battery():
    for h in specs(count=20):
        if h.type == "consumer":
            assert h.pv is None and h.battery is None
