"""Messages agents put into each other's inboxes."""

from dataclasses import dataclass

import numpy as np
import pandas as pd

from electricity_trading_mas.market.clearing import Fill, Order, Trade


@dataclass(frozen=True)
class MarketInfo:
    """Grid prices for the step and the last clearing result."""

    step: int
    timestamp: pd.Timestamp
    retail_price: float
    feed_in_price: float
    last_buyer_price: float | None
    last_seller_price: float | None
    last_volume_kwh: float


@dataclass(frozen=True)
class MeterReading:
    """A house's planned net injection (+ export) and how much PV it could cut."""

    house_id: int
    injection_kwh: float
    curtailable_kwh: float


@dataclass(frozen=True)
class Curtailment:
    """PV energy a house must not export this step."""

    curtailed_kwh: float


@dataclass(frozen=True)
class LineLoading:
    """Highest loading on the house's path to the grid this step."""

    loading: float


@dataclass(frozen=True)
class DayAheadInfo:
    """Gate closure: the delivery steps to bid for and their grid prices."""

    steps: np.ndarray
    timestamps: pd.DatetimeIndex
    retail_price: np.ndarray
    feed_in_price: np.ndarray


@dataclass(frozen=True)
class DayAheadBid:
    """A house's day-ahead order for one delivery step."""

    step: int
    order: Order


@dataclass(frozen=True)
class DayAheadTrade:
    """A day-ahead trade for one delivery step."""

    step: int
    trade: Trade


@dataclass(frozen=True)
class Commitment:
    """A house's day-ahead position for one delivery step."""

    step: int
    fill: Fill
