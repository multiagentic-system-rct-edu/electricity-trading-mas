import numpy as np

from electricity_trading_mas.config import load_config
from electricity_trading_mas.simulation.model import EnergyMarketModel
from electricity_trading_mas.simulation.training import pretrain

BASE = [
    "houses.count=6",
    "run.days=1",
    "run.step_minutes=60",
    "output.run_id=test",
    "strategies=[{name: q_learning, share: 0.5}, {name: truthful, share: 0.5}]",
]


def cfg(*overrides):
    return load_config(None, [*BASE, *overrides])


def test_no_training_by_default():
    assert pretrain(cfg()) == ({}, None)


def test_pretrain_returns_frozen_learners_only():
    strategies, log = pretrain(cfg("run.train_days=3"))
    h = log.frames()["houses"]
    assert h.timestamp.max() < EnergyMarketModel(cfg()).index[0]
    assert h.step.nunique() == 72
    learners = set(h[h.strategy == "q_learning"].house_id)
    assert set(strategies) == learners and learners
    assert all(not s.learning and np.abs(s.q).sum() > 0 for s in strategies.values())


def test_trained_strategies_used_and_named():
    c = cfg("run.train_days=2")
    strategies, _ = pretrain(c)
    m = EnergyMarketModel(c, strategies)
    assert all(m.houses[i].strategy is s for i, s in strategies.items())
    h = m.run().frames()["houses"]
    assert set(h.strategy) == {"q_learning", "truthful"}


def test_no_training_without_learners():
    c = cfg("run.train_days=2", "strategies=[{name: truthful, share: 1.0}]")
    assert pretrain(c) == ({}, None)
