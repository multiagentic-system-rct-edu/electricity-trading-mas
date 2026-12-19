from conftest import make_config, residuals
from energy_sim.config.config import LineLimitsConfig
from energy_sim.physics.models import Trade
from energy_sim.physics.simulation import PhysicalModel


def test_season_changes_over_a_year():
    m = PhysicalModel(make_config(n_steps=8760, n_houses=6))
    gen = next(h.generation_profile for h in m.houses if h.generation_profile.any())
    january, july = gen[: 24 * 31].mean(), gen[24 * 181 : 24 * 212].mean()
    assert july > 2 * january


def test_import_over_transformer_limit_is_met_and_flagged():
    limits = LineLimitsConfig(house_import_kw=1.0, transformer_kw=2.0)
    m = PhysicalModel(make_config(n_houses=4, line_limits=limits))
    m.step_environment()
    for h in m.houses:
        h.generation_kw, h.consumption_kw = 0.0, 3.0
    before = {h.id: h.budget for h in m.houses}
    res = m.apply([], [])
    assert all(v == 3.0 for v in res.grid_import_kw.values())
    assert all(abs(v) < 1e-9 for v in residuals(m, res).values())
    assert res.transformer_overload and all(res.overload_flags)
    assert res.curtailed_kw == 0.0
    assert all(abs(before[h.id] - h.budget - 0.30 * 3.0) < 1e-9 for h in m.houses)


def test_grid_trade_settles_at_tariff():
    m = PhysicalModel(make_config(n_houses=3))
    m.step_environment()
    res = m.apply([Trade("in", 0, None, 0.01, 1.0, 0), Trade("out", None, 1, 5.0, 1.0, 0)], [])
    prices = {t.trade_id: t.price for t in res.actual_trades}
    assert prices == {"in": 0.30, "out": 0.08}


def test_hook_gets_previous_result_and_house_info():
    m = PhysicalModel(make_config(n_houses=3))
    seen = []

    def hook(states, last):
        seen.append(last)
        assert [s.house_type for s in states] == [h.type for h in m.houses]
        assert all(s.hour_of_day == m.step % 24 for s in states)
        return [], []

    first = m.step_once(hook)
    m.step_once(hook)
    assert seen == [None, first]
