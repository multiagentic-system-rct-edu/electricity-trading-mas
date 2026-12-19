import pandas as pd
import pytest

from electricity_trading_mas.analytics.log import COLUMNS, StepLog

TS = pd.date_range("2026-06-01", periods=3, freq="15min", tz="Europe/Warsaw")


def line_row(name, flow):
    return dict.fromkeys(COLUMNS["lines"], 0.0) | {"line": name, "flow_kwh": flow}


def filled():
    log = StepLog("r1", 7)
    for step, ts in enumerate(TS):
        log.add("lines", step, ts, line_row("T", float(step)))
        log.add("lines", step, ts, line_row("A", float(step) / 2))
    log.add(
        "market",
        1,
        TS[1],
        dict.fromkeys(COLUMNS["market"], 1.0) | {"mechanism": "double_auction"},
    )
    return log


def test_frames_have_meta_columns():
    df = filled().frames()["lines"]
    assert list(df.columns[:4]) == ["run_id", "seed", "step", "timestamp"]
    assert len(df) == 6 and (df.run_id == "r1").all() and (df.seed == 7).all()


def test_last_step_only_highest_step():
    last = filled().last_step()
    assert list(last["lines"].step) == [2, 2]
    assert last["market"].empty and set(last) == set(COLUMNS)


def test_unknown_table_rejected():
    with pytest.raises(KeyError):
        filled().add("nope", 0, TS[0], {})


def test_unknown_column_rejected():
    with pytest.raises(KeyError):
        filled().add("lines", 0, TS[0], {"bogus": 1})


def test_write_round_trip(tmp_path):
    log = filled()
    log.write(tmp_path)
    for table, df in log.frames().items():
        back = pd.read_csv(tmp_path / f"{table}.csv")
        assert list(back.columns) == list(df.columns)
        if df.empty:
            assert back.empty
            continue
        back["timestamp"] = pd.to_datetime(back.timestamp, utc=True).dt.tz_convert(
            "Europe/Warsaw"
        )
        pd.testing.assert_frame_equal(back, df, check_dtype=False)
