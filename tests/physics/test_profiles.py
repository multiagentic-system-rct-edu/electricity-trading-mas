from dataclasses import replace
from datetime import date

import numpy as np
import pytest

from electricity_trading_mas.config import (
    LoadConfig,
    LocationConfig,
    RunConfig,
    WeatherConfig,
)
from electricity_trading_mas.physics.houses import HouseSpec, PVParams
from electricity_trading_mas.physics.profiles import load_energy, pv_energy
from electricity_trading_mas.physics.timeindex import simulation_index
from electricity_trading_mas.physics.weather import weather_series

TZ = "Europe/Warsaw"
PV = PVParams(5.0, 30.0, 180.0, -0.004, 0.14, 0.96)


def spec(load=None, annual=4000.0, hid=0):
    return HouseSpec(
        hid, "consumer", load or LoadConfig(), annual, None, None, 0.0, "idle"
    )


def idx(start=date(2026, 6, 1), days=1, step=15):
    return simulation_index(RunConfig(start=start, days=days, step_minutes=step), TZ)


def clear_day():
    i = idx()
    return weather_series(
        WeatherConfig(scenario="clear"), LocationConfig(), i, np.random.default_rng(0)
    )


def test_h25_scaled_to_annual_kwh():
    i = idx(date(2026, 1, 1), days=365)
    e = load_energy(spec(LoadConfig(noise_std=0)), i, 0.25, np.random.default_rng(0))
    assert e.sum() == pytest.approx(4000, rel=0.02)


@pytest.mark.parametrize("profile", ["h25", "g25", "l25"])
def test_profiles_positive(profile):
    e = load_energy(
        spec(LoadConfig(profile=profile)), idx(), 0.25, np.random.default_rng(0)
    )
    assert len(e) == 96 and (e >= 0).all() and e.sum() > 0


def test_load_noise_is_seeded_and_nonnegative():
    s = spec(LoadConfig(noise_std=2.0))
    a = load_energy(s, idx(), 0.25, np.random.default_rng(1))
    b = load_energy(s, idx(), 0.25, np.random.default_rng(1))
    c = load_energy(s, idx(), 0.25, np.random.default_rng(2))
    assert (a == b).all() and not (a == c).all() and (a >= 0).all()


def test_pv_zero_at_night_and_peak_bounded():
    w = clear_day()
    e = pv_energy(PV, w, 0.25)
    assert e[w.ghi.to_numpy() == 0].max() == 0
    assert 0 < e.max() <= 5.0 * (1 - 0.14) * 0.96 * 1.1 * 0.25


def test_south_beats_north():
    w = clear_day()
    assert (
        pv_energy(PV, w, 0.25).sum()
        > pv_energy(replace(PV, azimuth=0.0), w, 0.25).sum()
    )


def test_load_file_mode(tmp_path):
    f = tmp_path / "load.csv"
    rows = [f"2026-06-01 {h:02d}:00,2.0,{h}" for h in range(24)]
    f.write_text("timestamp,3,4\n" + "\n".join(rows) + "\n")
    e = load_energy(
        spec(LoadConfig(file=f, noise_std=0), hid=3),
        idx(),
        0.25,
        np.random.default_rng(0),
    )
    assert e == pytest.approx(np.full(96, 0.5))
