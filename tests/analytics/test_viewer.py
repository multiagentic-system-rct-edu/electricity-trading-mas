import matplotlib

matplotlib.use("Agg")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402

from electricity_trading_mas.analytics.viewer import (  # noqa: E402
    LiveSource,
    ReplaySource,
    Viewer,
    loading_color,
)
from electricity_trading_mas.cli import main  # noqa: E402
from electricity_trading_mas.config import load_config  # noqa: E402
from electricity_trading_mas.simulation.model import EnergyMarketModel  # noqa: E402

SETS = ["houses.count=6", "run.days=1", "run.step_minutes=60", "output.run_id=v"]


def model():
    return EnergyMarketModel(load_config(None, SETS))


def built(source):
    v = Viewer(source)
    v.build()
    return v


def test_live_viewer_steps_model():
    v = built(LiveSource(model()))
    assert v.frame.step == 0 and len(v.frame.houses) == 6
    v.advance(2)
    assert v.frame.step == 2 and "02:00" in v.title_text()
    assert "розница" in v.title_text()


def test_replay_matches_live(tmp_path):
    assert (
        main([x for s in [*SETS, f"output.dir={tmp_path}"] for x in ("--set", s)]) == 0
    )
    live, replay = LiveSource(model()), ReplaySource(tmp_path / "v")
    for _ in range(24):
        a, b = live.next_frame(), replay.next_frame()
        cols = ["house_id", "load_kwh", "grid_import_kwh", "balance"]
        assert np.allclose(a.houses[cols].astype(float), b.houses[cols].astype(float))
        assert a.timestamp == b.timestamp
    assert replay.next_frame() is None and live.next_frame() is None


def test_end_of_data_pauses():
    v = built(LiveSource(model()))
    v.advance(100)
    assert v.finished and v.paused and v.frame.step == 23


def test_click_selects_house_and_card_shows_it():
    v = built(LiveSource(model()))
    house = int(v.source.network.dropna(subset=["house_id"]).iloc[0].house_id)
    x, y = v.positions[house]
    v.on_click(type("E", (), {"inaxes": v.ax_map, "xdata": x + 0.05, "ydata": y})())
    assert v.selected == house
    text = v.card_text()
    assert f"Дом {house}" in text and "Баланс" in text and "Загрузка линии" in text


def test_card_shows_battery_for_battery_house():
    v = built(LiveSource(model()))
    row = v.frame.houses[v.frame.houses.house_type == "pv_battery"].iloc[0]
    v.select_house(int(row.house_id))
    assert "Заряд" in v.card_text() and "СЭС + батарея" in v.card_text()


@pytest.mark.parametrize(
    ("loading", "color"), [(0.2, "#5cb85c"), (0.9, "#f0ad4e"), (1.2, "#d9534f")]
)
def test_loading_color(loading, color):
    assert loading_color(loading) == color


def test_overloaded_line_drawn_red():
    sets = ["network.line_capacity_kw=0.1", "network.physical_curtailment=false"]
    cfg = load_config(None, [*SETS, *sets, "run.start=2026-06-21"])
    v = built(LiveSource(EnergyMarketModel(cfg)))
    v.advance(12)
    colors = [matplotlib.colors.to_hex(c) for c in v._lines.get_colors()]
    assert "#d9534f" in colors


def test_cli_view_and_replay(tmp_path, monkeypatch):
    shown = []
    monkeypatch.setattr(Viewer, "show", lambda self: shown.append(type(self.source)))
    args = [x for s in [*SETS, f"output.dir={tmp_path}"] for x in ("--set", s)]
    assert main([*args, "--view"]) == 0
    assert main(["--replay", str(tmp_path / "v")]) == 0
    assert shown == [LiveSource, ReplaySource]
    assert isinstance(pd.read_csv(tmp_path / "v" / "houses.csv"), pd.DataFrame)


def test_charts_follow_the_run():
    v = built(LiveSource(model()))
    v.advance(5)
    v.draw()
    load, pv, imp, exp = v._grid_lines
    assert len(load.get_xdata()) == 6
    total = sum(v.history["load"])
    assert total == pytest.approx(
        sum(v.houses_history[i]["load"][k] for i in v._ids for k in range(6))
    )
    assert len(v._price_lines[0].get_ydata()) == 6


def test_house_chart_shows_selected_house():
    v = built(LiveSource(model()))
    assert all(len(line.get_xdata()) == 0 for line in v._house_lines)
    v.advance(3)
    v.select_house(2)
    v.draw()
    load = v._house_lines[0].get_ydata()
    assert len(load) == 4 and load[-1] == pytest.approx(v._house(2)["load_kwh"])
    assert "Дом 2" in v.ax_house.get_title()
