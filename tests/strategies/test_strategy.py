import numpy as np
import pandas as pd
import pytest

from electricity_trading_mas.strategies import (
    Action,
    Observation,
    make_strategy,
    register,
)

OBS = Observation(
    step=0,
    timestamp=pd.Timestamp("2026-06-01", tz="Europe/Warsaw"),
    house_id=0,
    house_type="pv",
    step_hours=0.25,
    load_kwh=0.2,
    pv_kwh=0.5,
    soc_kwh=None,
    battery=None,
    net_kwh=-0.3,
    committed_kwh=0.0,
    retail_price=0.3,
    feed_in_price=0.08,
    last_buyer_price=None,
    last_seller_price=None,
    last_volume_kwh=0.0,
    line_loading=0.0,
    balance=0.0,
)


def test_passive_does_nothing():
    s = make_strategy("passive", {}, np.random.default_rng(0))
    assert s.decide(OBS) == Action()


def test_unknown_name_lists_known():
    with pytest.raises(KeyError, match="passive"):
        make_strategy("nope", {}, np.random.default_rng(0))


def test_registered_strategy_gets_params_and_rng():
    @register("echo_test")
    class Echo:
        def __init__(self, params, rng):
            self.params, self.rng = params, rng

        def decide(self, obs):
            return Action()

        def on_result(self, result):
            pass

    rng = np.random.default_rng(0)
    s = make_strategy("echo_test", {"a": 1}, rng)
    assert s.params == {"a": 1} and s.rng is rng


def test_duplicate_name_rejected():
    with pytest.raises(ValueError):
        register("passive")(lambda params, rng: None)
