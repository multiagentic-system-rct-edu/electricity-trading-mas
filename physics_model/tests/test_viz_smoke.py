from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")

from conftest import make_config
from energy_sim.config.config import VizConfig
from energy_sim.logging.csv_logger import CSVLogger
from energy_sim.physics.models import HouseSnapshot
from energy_sim.physics.simulation import PhysicalModel
from energy_sim.viz.viewer import CsvSource, ModelSource, Viewer, replay


def test_snapshot_per_house():
    m = PhysicalModel(make_config(n_houses=7))
    res = m.step_once()
    snaps = m.snapshot(res)
    assert len(snaps) == 7 and all(isinstance(s, HouseSnapshot) for s in snaps)
    assert [s.house_id for s in snaps] == list(range(7))


def test_viewer_draws_and_click_selects():
    m = PhysicalModel(make_config(n_houses=5))
    v = Viewer(ModelSource(m), VizConfig(layout="circle"))
    v.build()
    for _ in range(3):
        v.advance(1)
    v.draw()
    v.fig.canvas.draw()
    x, y = v.positions[2]
    v.on_click(SimpleNamespace(inaxes=v.ax_map, xdata=x + 0.05, ydata=y))
    assert v.selected == 2 and "Дом 2" in v._card.get_text()
    was = v.paused
    v.on_key(SimpleNamespace(key=" "))
    assert v.paused != was
    v.on_key(SimpleNamespace(key="3"))
    assert v.speed == 10.0


def test_replay_from_csv(tmp_path):
    p = tmp_path / "x.csv"
    m = PhysicalModel(make_config(n_houses=4, n_steps=5))
    with CSVLogger(p) as lg:
        m.attach_logger(lg)
        m.run()
    src = CsvSource(p)
    assert src.house_ids == [0, 1, 2, 3] and src.n_steps == 5
    v = replay(p, VizConfig())
    v.build()
    v.draw()
    v.fig.canvas.draw()
