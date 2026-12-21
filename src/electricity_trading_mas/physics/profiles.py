"""Per-house energy series: PV output (pvlib) and load (demandlib BDEW)."""

import numpy as np
import pandas as pd
import pvlib
from demandlib import bdew

from electricity_trading_mas.physics.houses import HouseSpec, PVParams
from electricity_trading_mas.physics.timeindex import read_timeseries, to_step

LOAD_PROFILES = {"h25": bdew.H25, "g25": bdew.G25, "l25": bdew.L25}


def pv_energy(pv: PVParams, weather: pd.DataFrame, step_hours: float) -> np.ndarray:
    """Return PV energy in kWh per step (PVWatts DC, Faiman cell temperature)."""
    poa = pvlib.irradiance.get_total_irradiance(
        pv.tilt,
        pv.azimuth,
        weather["solar_zenith"],
        weather["solar_azimuth"],
        weather["dni"],
        weather["ghi"],
        weather["dhi"],
        dni_extra=weather["dni_extra"],
        model="haydavies",
    )["poa_global"].fillna(0.0)
    temp_cell = pvlib.temperature.faiman(
        poa, weather["temp_air"], weather["wind_speed"]
    )
    dc_w = pvlib.pvsystem.pvwatts_dc(poa, temp_cell, pv.kwp * 1000, pv.gamma_pdc)
    ac_kw = np.asarray(dc_w) * (1 - pv.system_losses) * pv.inverter_efficiency / 1000
    return np.clip(ac_kw * step_hours, 0.0, None)


def load_energy(
    spec: HouseSpec,
    index: pd.DatetimeIndex,
    step_hours: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Return load in kWh per step with seeded multiplicative noise.

    File mode reads average kW per house id column.
    """
    cfg = spec.load
    if cfg.file is not None:
        df = read_timeseries(cfg.file, str(index.tz))[[str(spec.id)]]
        kwh = to_step(df, index).iloc[:, 0].to_numpy() * step_hours
    else:
        watts = LOAD_PROFILES[cfg.profile](index, holidays=list(cfg.holidays) or None)
        kwh = np.asarray(watts) / 1000 * spec.annual_kwh / 1000 * step_hours
    noise = np.maximum(0.0, 1 + cfg.noise_std * rng.standard_normal(len(index)))
    return np.asarray(kwh * noise, dtype=float)
