"""Messages agents put into each other's inboxes."""

from dataclasses import dataclass

import pandas as pd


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
