"""Day-ahead stage: when gates close and which steps they deliver."""

from datetime import time

import numpy as np
import pandas as pd


def day_ahead_gates(index: pd.DatetimeIndex, gate: time) -> dict[int, np.ndarray]:
    """Map gate steps to the delivery steps they clear.

    The first day is cleared at step 0; each next day at the first step of the
    day before at or after ``gate`` (local time). Days not in ``index`` are skipped.
    """
    dates = np.asarray(index.date)
    minutes = index.hour * 60 + index.minute
    days = list(dict.fromkeys(dates))
    out: dict[int, np.ndarray] = {0: np.flatnonzero(dates == days[0])}
    for day, nxt in zip(days, days[1:], strict=False):
        at = np.flatnonzero((dates == day) & (minutes >= gate.hour * 60 + gate.minute))
        if len(at):
            g = int(at[0])
            out[g] = np.concatenate([out.get(g, []), np.flatnonzero(dates == nxt)])
    return {g: s.astype(int) for g, s in out.items()}
