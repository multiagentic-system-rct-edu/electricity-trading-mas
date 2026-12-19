"""Grid retail and feed-in prices per step."""

import numpy as np
import pandas as pd

from electricity_trading_mas.config import TariffConfig
from electricity_trading_mas.physics.timeindex import read_timeseries


def grid_prices(cfg: TariffConfig, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Return ``retail`` and ``feed_in`` per step from the periods or the file."""
    if cfg.file is not None:
        df = read_timeseries(cfg.file, str(index.tz))[["retail", "feed_in"]]
        if df.index[0] > index[0]:
            raise ValueError(
                f"tariff file starts at {df.index[0]}, does not cover {index[0]}"
            )
        return df.reindex(df.index.union(index)).ffill().reindex(index)

    minutes = index.hour * 60 + index.minute
    weekend = index.day_of_week >= 5
    out = pd.DataFrame(np.nan, index=index, columns=["retail", "feed_in"])
    for p in reversed(cfg.periods):  # earlier periods overwrite later ones
        s, e = p.start.hour * 60 + p.start.minute, p.end.hour * 60 + p.end.minute
        if s < e:
            in_time = (minutes >= s) & (minutes < e)
        elif s > e:
            in_time = (minutes >= s) | (minutes < e)
        else:
            in_time = np.ones(len(index), dtype=bool)
        if p.days != "all":
            in_time &= weekend if p.days == "weekend" else ~weekend
        out.loc[in_time, ["retail", "feed_in"]] = [p.retail, p.feed_in]
    missing = out.index[out.retail.isna()]
    if len(missing):
        raise ValueError(f"no tariff period covers {missing[0]}")
    return out
