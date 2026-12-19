from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from electricity_trading_mas.config import load_config, sample

ROOT = Path(__file__).parents[1]


def test_defaults_load():
    cfg = load_config(None)
    assert cfg.location.name == "Warsaw"
    assert cfg.run.step_minutes == 15


def test_default_yaml_matches_defaults():
    assert load_config(ROOT / "configs/default.yaml") == load_config(None)


def test_override_nested_and_list():
    cfg = load_config(
        None,
        [
            "houses.count=30",
            "houses.types.0.share=0.5",
            "houses.types.1.share=0.2",
            "run.seed=7",
        ],
    )
    assert (cfg.houses.count, cfg.houses.types[0].share, cfg.run.seed) == (30, 0.5, 7)


def test_override_without_equals_rejected():
    with pytest.raises(ValueError):
        load_config(None, ["run.seed"])


def test_unknown_key_rejected():
    with pytest.raises(ValidationError):
        load_config(None, ["run.sed=1"])


def test_shares_must_sum_to_one():
    with pytest.raises(ValidationError):
        load_config(None, ["houses.types.0.share=0.9"])


def test_range_min_le_max():
    with pytest.raises(ValidationError):
        load_config(None, ["houses.types.1.pv.kwp=[8, 3]"])


def test_pv_battery_requires_battery():
    with pytest.raises(ValidationError):
        load_config(None, ["houses.types.2.battery=null"])


def test_pv_type_requires_pv():
    with pytest.raises(ValidationError):
        load_config(None, ["houses.types.1.pv=null"])


def test_step_must_divide_day():
    with pytest.raises(ValidationError):
        load_config(None, ["run.step_minutes=7"])


def test_strategy_share_or_houses():
    with pytest.raises(ValidationError):
        load_config(None, ["strategies=[{name: passive, share: 1.0, houses: [1]}]"])
    with pytest.raises(ValidationError):
        load_config(None, ["strategies=[{name: passive}]"])


def test_soc_order():
    with pytest.raises(ValidationError):
        load_config(None, ["houses.types.2.battery.soc_initial=0.05"])


def test_k_in_unit_interval():
    with pytest.raises(ValidationError):
        load_config(None, ["market.k=1.5"])


def test_sample_range_and_scalar():
    rng = np.random.default_rng(0)
    assert sample(2.0, rng) == 2.0
    assert 3 <= sample((3, 8), rng) <= 8
