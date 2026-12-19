"""Simulation time index and reading timestamped CSV series."""

from pathlib import Path
from typing import cast

import pandas as pd
from pandas.tseries.offsets import Tick

from electricity_trading_mas.config import RunConfig


def simulation_index(run: RunConfig, timezone: str) -> pd.DatetimeIndex:
    """Return the step start times; DST days have 23 or 25 hours of steps."""
    start = pd.Timestamp(run.start).tz_localize(timezone)
    end = (pd.Timestamp(run.start) + pd.Timedelta(days=run.days)).tz_localize(timezone)
    return pd.date_range(
        start, end, freq=f"{run.step_minutes}min", inclusive="left", name="timestamp"
    )


def step_of(index: pd.DatetimeIndex) -> pd.Timedelta:
    """Return the fixed step length of a simulation index."""
    return pd.Timedelta(cast(Tick, index.freq))


def read_timeseries(path: Path, timezone: str) -> pd.DataFrame:
    """Read a CSV with a ``timestamp`` column; naive times are taken as local."""
    df = pd.read_csv(path)
    ts = df.pop("timestamp").astype(str)
    if ts.str.contains(r"(?:Z|[+-]\d\d:?\d\d)$").all():
        index = pd.DatetimeIndex(pd.to_datetime(ts, utc=True)).tz_convert(timezone)
    else:
        index = pd.DatetimeIndex(pd.to_datetime(ts)).tz_localize(
            timezone, ambiguous="infer", nonexistent="shift_forward"
        )
    df.index = index
    return df.sort_index().astype(float)


def to_step(df: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Resample interval-start data to ``index``; gaps are interpolated in time.

    Coarser data is held over its interval, finer data is averaged.
    """
    step = step_of(index)
    src_step = pd.Series(df.index).diff().min()
    if df.index[0] > index[0] or df.index[-1] + src_step < index[-1] + step:
        raise ValueError(
            f"data from {df.index[0]} to {df.index[-1]} does not cover "
            f"{index[0]} .. {index[-1]}"
        )
    grid = pd.date_range(df.index[0], df.index[-1], freq=src_step)
    full = df.reindex(df.index.union(grid)).interpolate("time").reindex(grid)
    if src_step >= step:
        return full.reindex(index, method="ffill")
    return full.resample(step).mean().reindex(index)
