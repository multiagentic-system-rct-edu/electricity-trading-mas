import dataclasses

import numpy as np

from conftest import make_config
from energy_sim.physics.profiles import build_consumption_profile, build_generation_profile
from energy_sim.physics.simulation import PhysicalModel


def run_csv(tmp_path, name, seed):
    p = tmp_path / name
    cfg = make_config(seed=seed, n_steps=72,
                      logging=dataclasses.replace(make_config().logging, path=str(p)))
    PhysicalModel(cfg).run()
    return p.read_bytes()


def test_same_seed_identical_csv(tmp_path):
    assert run_csv(tmp_path, "a.csv", 7) == run_csv(tmp_path, "b.csv", 7)


def test_different_seed_differs(tmp_path):
    assert run_csv(tmp_path, "a.csv", 7) != run_csv(tmp_path, "c.csv", 8)


def test_profiles_reproducible():
    cfg = make_config(n_steps=200)
    assert np.array_equal(build_consumption_profile(cfg, 3), build_consumption_profile(cfg, 3))
    assert np.array_equal(build_generation_profile(cfg, 3, True), build_generation_profile(cfg, 3, True))
    assert not np.array_equal(build_consumption_profile(cfg, 3), build_consumption_profile(cfg, 4))


def test_generation_zero_at_night_and_without_panel():
    cfg = make_config(n_steps=48, start_season="summer")
    g = build_generation_profile(cfg, 0, True)
    assert g[:6].sum() == 0 and g[18:30].sum() == 0 and g[12] > 0
    assert build_generation_profile(cfg, 0, False).sum() == 0


def test_seasons():
    w = build_consumption_profile(make_config(n_steps=240, start_season="winter"), 1).mean()
    s = build_consumption_profile(make_config(n_steps=240, start_season="summer"), 1).mean()
    gw = build_generation_profile(make_config(n_steps=240, start_season="winter"), 1, True).sum()
    gs = build_generation_profile(make_config(n_steps=240, start_season="summer"), 1, True).sum()
    assert w > s and gs > gw
