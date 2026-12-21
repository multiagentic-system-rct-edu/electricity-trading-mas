"""Weather per step: synthetic (clear sky x AR(1) clearness) or from a file."""

import numpy as np
import pandas as pd
import pvlib

from electricity_trading_mas.config import LocationConfig, WeatherConfig
from electricity_trading_mas.physics.timeindex import read_timeseries, step_of, to_step

SCENARIOS: dict[str, tuple[float, float, float]] = {
    "clear": (0.95, 0.03, 0.9),
    "mixed": (0.7, 0.2, 0.8),
    "overcast": (0.35, 0.1, 0.9),
    "variable": (0.6, 0.3, 0.5),
}
"""Clear-sky index (mean, std, persistence) per scenario."""

COLUMNS = ["ghi", "dni", "dhi", "temp_air", "wind_speed"]
COLUMNS += ["solar_zenith", "solar_azimuth", "dni_extra"]


def clearness_index(
    mean: float, std: float, persistence: float, n: int, rng: np.random.Generator
) -> np.ndarray:
    """AR(1) clear-sky index starting at ``mean``, clipped to [0, 1]."""
    eps = rng.standard_normal(n) * std * np.sqrt(1 - persistence**2)
    k = np.empty(n)
    prev = mean
    for i in range(n):
        prev = mean + persistence * (prev - mean) + eps[i]
        k[i] = prev
    return np.clip(k, 0.0, 1.0)


def weather_series(
    cfg: WeatherConfig,
    location: LocationConfig,
    index: pd.DatetimeIndex,
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Return irradiance, temperature and sun position per step.

    Values are computed at interval midpoints and reported on ``index``.
    """
    loc = pvlib.location.Location(
        location.latitude, location.longitude, location.timezone, location.altitude
    )
    mid = index + step_of(index) / 2
    hour = (mid.hour + mid.minute / 60).to_numpy()
    temp = cfg.temp_mean_c + cfg.temp_amplitude_c * np.sin(2 * np.pi * (hour - 9) / 24)
    out = pd.DataFrame(index=index, columns=COLUMNS, dtype=float)
    out["temp_air"] = temp
    out["wind_speed"] = cfg.wind_speed

    if cfg.mode == "file":
        assert cfg.file is not None
        data = to_step(read_timeseries(cfg.file, location.timezone), index)
        for col in ("ghi", "temp_air", "wind_speed"):
            if col in data:
                out[col] = data[col].to_numpy()
    else:
        m, s, p = SCENARIOS[cfg.scenario]
        m = m if cfg.clearness_mean is None else cfg.clearness_mean
        s = s if cfg.clearness_std is None else cfg.clearness_std
        p = p if cfg.persistence is None else cfg.persistence
        clear = loc.get_clearsky(mid, model=cfg.clearsky_model)["ghi"].to_numpy()
        out["ghi"] = clear * clearness_index(m, s, p, len(index), rng)

    sun = loc.get_solarposition(mid)
    split = pvlib.irradiance.erbs(out["ghi"].to_numpy(), sun["zenith"].to_numpy(), mid)
    out["dni"] = np.asarray(split["dni"])
    out["dhi"] = np.asarray(split["dhi"])
    out["solar_zenith"] = sun["apparent_zenith"].to_numpy()
    out["solar_azimuth"] = sun["azimuth"].to_numpy()
    out["dni_extra"] = np.asarray(pvlib.irradiance.get_extra_radiation(mid))
    return out
