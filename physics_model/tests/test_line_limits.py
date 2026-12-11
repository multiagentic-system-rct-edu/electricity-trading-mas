import dataclasses

from conftest import make_config, residuals, with_limits
from energy_sim.config.config import LineLimitsConfig
from energy_sim.physics.models import Trade
from energy_sim.physics.simulation import PhysicalModel


def model(rule: str, **ll) -> PhysicalModel:
    base = dict(house_import_kw=2.0, house_export_kw=10.0, transformer_kw=100.0, overload_rule=rule)
    base.update(ll)
    m = PhysicalModel(make_config(n_houses=4, line_limits=LineLimitsConfig(**base)))
    m.step_environment()
    return m


def test_reject_drops_trade():
    m = model("reject")
    res = m.apply([Trade("t", 0, 1, 0.2, 5.0, 0)], [])
    assert res.actual_trades == [] and len(res.rejected_trades) == 1
    assert res.local_bought_kw[0] == 0 and res.overload_flags[0] == 1


def test_curtail_trims_trade():
    m = model("curtail")
    res = m.apply([Trade("t", 0, 1, 0.2, 5.0, 0)], [])
    assert len(res.actual_trades) == 1
    assert abs(res.actual_trades[0].volume_kw - 2.0) < 1e-12      # лимит импорта покупателя
    assert abs(res.local_bought_kw[0] - 2.0) < 1e-12 and res.overload_flags[0] == 1


def test_trade_fits_no_flag():
    m = model("reject")
    res = m.apply([Trade("t", 0, 1, 0.2, 1.0, 0)], [])
    assert len(res.actual_trades) == 1 and res.local_bought_kw[0] == 1.0


def test_transformer_cap_on_total_exchange():
    m = model("curtail", house_import_kw=50.0, transformer_kw=1.0)
    for h in m.houses:
        h.generation_kw, h.consumption_kw = 0.0, 3.0
    res = m.apply([], [])
    assert sum(res.grid_import_kw.values()) <= 1.0 + 1e-9
    assert res.transformer_overload and res.curtailed_kw > 0
    # баланс с учётом недоданной нагрузки
    for i, v in residuals(m, res).items():
        assert abs(v + res.shed_kw[i]) < 1e-9


def test_house_export_limit_spills_generation():
    m = model("curtail", house_export_kw=1.0)
    h = m.houses[0]
    h.generation_kw, h.consumption_kw = 5.0, 0.0
    res = m.apply([], [])
    assert abs(res.grid_export_kw[0] - 1.0) < 1e-9 and abs(res.spilled_kw[0] - 4.0) < 1e-9
