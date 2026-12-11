import dataclasses

import pytest

from energy_sim.config.config import (BatteryConfig, Config, ConfigError, GridConfig,
                                      LineLimitsConfig)


def test_default_ok():
    assert Config().n_houses == 10


@pytest.mark.parametrize("kwargs, field", [
    (dict(house_mix={"consumer": 0.5, "prosumer_no_battery": 0.3, "prosumer_with_battery": 0.3}), "house_mix"),
    (dict(house_mix={"consumer": 1.0}), "house_mix"),
    (dict(grid=GridConfig(retail_price=0.1, feed_in_price=0.2)), "grid.feed_in_price"),
    (dict(n_houses=0), "n_houses"),
    (dict(dt_hours=0), "dt_hours"),
    (dict(n_steps=0), "n_steps"),
    (dict(seed=-1), "seed"),
    (dict(start_season="monsoon"), "start_season"),
    (dict(battery=BatteryConfig(soc_min_frac=0.9, soc_max_frac=0.5)), "battery.soc_min_frac"),
    (dict(battery=BatteryConfig(round_trip_efficiency=1.5)), "battery.round_trip_efficiency"),
    (dict(line_limits=LineLimitsConfig(overload_rule="explode")), "line_limits.overload_rule"),
])
def test_invalid_configs(kwargs, field):
    with pytest.raises(ConfigError, match=field):
        Config(**kwargs)


def test_replace_revalidates():
    with pytest.raises(ConfigError, match="n_houses"):
        dataclasses.replace(Config(), n_houses=-3)


def test_yaml_matches_default():
    pytest.importorskip("yaml")
    from pathlib import Path
    path = Path(__file__).resolve().parents[1] / "config" / "default.yaml"
    assert Config.from_yaml(path) == Config()


def test_yaml_unknown_field(tmp_path):
    pytest.importorskip("yaml")
    p = tmp_path / "bad.yaml"
    p.write_text("n_houses: 5\nbattery:\n  capacity: 3\n")
    with pytest.raises(ConfigError, match="battery.capacity"):
        Config.from_yaml(p)


@pytest.mark.parametrize("n", [3, 5, 10, 20, 50])
def test_house_counts_and_mix(n):
    from energy_sim.physics.simulation import PhysicalModel
    m = PhysicalModel(Config(n_houses=n, n_steps=2))
    assert len(m.houses) == n
