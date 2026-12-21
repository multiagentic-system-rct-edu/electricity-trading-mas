from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from electricity_trading_mas.config import LocationConfig, RunConfig, WeatherConfig
from electricity_trading_mas.physics.timeindex import simulation_index
from electricity_trading_mas.physics.weather import weather_series

DATA = Path(__file__).parents[1] / "data"
LOC = LocationConfig()
TZ = LOC.timezone


def june(days=7, step=15):
    return simulation_index(
        RunConfig(start=date(2026, 6, 1), days=days, step_minutes=step), TZ
    )


def w(seed=0, idx=None, **kw):
    return weather_series(
        WeatherConfig(**kw),
        LOC,
        june() if idx is None else idx,
        np.random.default_rng(seed),
    )


@pytest.mark.parametrize(
    ("day", "steps"), [(date(2026, 10, 25), 100), (date(2026, 3, 29), 92)]
)
def test_index_dst_days(day, steps):
    idx = simulation_index(RunConfig(start=day, days=1), TZ)
    assert len(idx) == steps
    assert str(idx.tz) == TZ


def test_columns_and_index():
    df = w()
    assert df.index.equals(june())
    assert list(df.columns) == [
        "ghi",
        "dni",
        "dhi",
        "temp_air",
        "wind_speed",
        "solar_zenith",
        "solar_azimuth",
        "dni_extra",
    ]
    assert not df.isna().any().any()


def test_synthetic_zero_at_night_positive_at_noon():
    df = w()
    assert df.ghi.between_time("23:00", "02:00").max() == 0
    assert df.ghi.at_time("12:00").min() > 0


def test_scenarios_ordered_by_energy():
    sums = [w(scenario=s).ghi.sum() for s in ("clear", "mixed", "overcast")]
    assert sums[0] > sums[1] > sums[2]


def test_scenario_override():
    assert (
        w(scenario="clear", clearness_mean=0.3).ghi.sum()
        < w(scenario="clear").ghi.sum()
    )


def test_same_seed_same_weather():
    pd.testing.assert_frame_equal(w(seed=1), w(seed=1))
    assert not w(seed=1).equals(w(seed=2))


def test_temperature_peaks_mid_afternoon():
    t = w().temp_air
    assert t.at_time("15:00").iloc[0] > t.at_time("03:00").iloc[0]


def test_file_hourly_resampled_with_gap():
    idx = june(days=2)
    df = w(idx=idx, mode="file", file=DATA / "weather_hourly.csv")
    assert len(df) == len(idx) and not df.isna().any().any()
    raw = pd.read_csv(DATA / "weather_hourly.csv")
    day2 = raw[raw.timestamp.str.startswith("2026-06-02")].ghi.mean()
    assert df.ghi.loc["2026-06-02"].mean() == pytest.approx(day2)
    assert df.ghi.loc["2026-06-01 12:30"] == pytest.approx((739.1 + 800.0) / 2)
    assert df.wind_speed.eq(1.0).all()


def test_file_must_cover_index():
    with pytest.raises(ValueError, match="cover"):
        w(idx=june(days=3), mode="file", file=DATA / "weather_hourly.csv")


@pytest.mark.parametrize("model", ["ineichen", "haurwitz", "simplified_solis"])
def test_all_clearsky_models_run(model):
    df = w(clearsky_model=model)
    assert np.isfinite(df[["ghi", "dni", "dhi"]].to_numpy()).all()
    assert df.ghi.max() > 0
