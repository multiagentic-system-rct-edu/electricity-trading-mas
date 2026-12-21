from datetime import date, time

import pytest

from electricity_trading_mas.config import RunConfig, TariffConfig, TariffPeriod
from electricity_trading_mas.market.tariff import grid_prices
from electricity_trading_mas.physics.timeindex import simulation_index

TZ = "Europe/Warsaw"


def idx(day=date(2026, 6, 1), days=1):
    return simulation_index(RunConfig(start=day, days=days), TZ)


def test_tariff_night_day():
    p = grid_prices(TariffConfig(), idx())
    assert p.loc["2026-06-01 03:00"].retail == 0.20
    assert p.loc["2026-06-01 12:00"].retail == 0.30
    assert list(p.columns) == ["retail", "feed_in"]


def test_tariff_local_time_on_dst_day():
    p = grid_prices(TariffConfig(), idx(date(2026, 10, 25)))
    assert p.loc["2026-10-25 07:00"].retail == 0.30
    assert p.loc["2026-10-25 06:45"].retail == 0.20


def test_tariff_gap_rejected():
    cfg = TariffConfig(
        periods=[TariffPeriod(start=time(7), end=time(22), retail=0.3, feed_in=0.08)]
    )
    with pytest.raises(ValueError, match="2026-06-01 00:00"):
        grid_prices(cfg, idx())


def test_tariff_weekend_period():
    cfg = TariffConfig(
        periods=[
            TariffPeriod(
                start=time(0), end=time(0), retail=0.1, feed_in=0.05, days="weekend"
            ),
            TariffPeriod(start=time(0), end=time(0), retail=0.3, feed_in=0.05),
        ]
    )
    p = grid_prices(cfg, idx(date(2026, 6, 5), days=2))  # Friday, Saturday
    assert p.loc["2026-06-05"].retail.eq(0.3).all()
    assert p.loc["2026-06-06"].retail.eq(0.1).all()


def test_tariff_file(tmp_path):
    f = tmp_path / "prices.csv"
    f.write_text(
        "timestamp,retail,feed_in\n"
        "2026-06-01 00:00,0.2,0.05\n"
        "2026-06-01 12:00,0.4,0.06\n"
    )
    p = grid_prices(TariffConfig(file=f), idx())
    assert p.loc["2026-06-01 11:45"].retail == 0.2
    assert p.loc["2026-06-01 18:00"].retail == 0.4


def test_tariff_file_must_start_before_index(tmp_path):
    f = tmp_path / "prices.csv"
    f.write_text("timestamp,retail,feed_in\n2026-06-01 12:00,0.4,0.06\n")
    with pytest.raises(ValueError, match="cover"):
        grid_prices(TariffConfig(file=f), idx())
