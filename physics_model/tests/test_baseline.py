from conftest import make_config, residuals
from energy_sim.physics.market import GridOnlyMarket
from energy_sim.physics.simulation import PhysicalModel


def test_grid_only_market_returns_nothing():
    assert GridOnlyMarket().clear([], 0) == []


def test_baseline_no_local_trades_balance_ok():
    m = PhysicalModel(make_config(n_steps=72, n_houses=20))
    total_grid = 0.0
    for _ in range(72):
        res = m.step_once()
        assert res.actual_trades == []
        assert all(v == 0 for v in res.local_bought_kw.values())
        assert all(v == 0 for v in res.local_sold_kw.values())
        assert all(abs(v) < 1e-9 for v in residuals(m, res).values())
        total_grid += sum(res.grid_import_kw.values()) + sum(res.grid_export_kw.values())
    assert total_grid > 0


def test_baseline_budget_matches_tariff():
    m = PhysicalModel(make_config(n_steps=24, n_houses=5))
    expected = {h.id: 0.0 for h in m.houses}
    for _ in range(24):
        r = m.step_once()
        for i in expected:
            expected[i] += -0.30 * r.grid_import_kw[i] + 0.08 * r.grid_export_kw[i]
    for h in m.houses:
        assert abs(h.cumulative_revenue - expected[h.id]) < 1e-9
        assert abs(h.budget - (100.0 + expected[h.id])) < 1e-9
