import numpy as np

from conftest import make_config, residuals
from energy_sim.physics.models import BatteryDecision, Trade
from energy_sim.physics.simulation import PhysicalModel


def test_balance_every_step_with_trades_and_battery():
    cfg = make_config(n_steps=96, n_houses=10)
    m = PhysicalModel(cfg)
    rng = np.random.default_rng(0)
    for _ in range(cfg.n_steps):
        m.step_environment()
        dec = [BatteryDecision(h.id, float(rng.uniform(0, 6)), float(rng.uniform(0, 6)))
               for h in m.houses if h.battery]
        trades = []
        for k in range(3):
            b, s = rng.choice(len(m.houses), 2, replace=False)
            trades.append(Trade(f"t{m.step}-{k}", int(b), int(s), 0.15, float(rng.uniform(0.1, 2)), m.step))
        res = m.apply(trades, dec)
        r = residuals(m, res)
        # с урезаниями: residual = spilled - shed; без них — строго 0
        for i, v in r.items():
            assert abs(v - (res.spilled_kw[i] - res.shed_kw[i])) < 1e-9
        assert abs(res.curtailed_kw - sum(res.spilled_kw.values()) - sum(res.shed_kw.values())) < 1e-9
        assert sum(res.local_bought_kw.values()) == sum(res.local_sold_kw.values()) or \
            abs(sum(res.local_bought_kw.values()) - sum(res.local_sold_kw.values())) < 1e-9


def test_money_is_conserved_for_local_trades():
    m = PhysicalModel(make_config(n_houses=3))
    m.step_environment()
    before = sum(h.budget for h in m.houses)
    res = m.apply([Trade("t", 0, 1, 0.2, 1.0, 0)], [])
    # внутренний перевод не создаёт и не теряет деньги; изменение = только обмен с сетью
    grid_money = sum(-0.30 * res.grid_import_kw[h.id] + 0.08 * res.grid_export_kw[h.id] for h in m.houses)
    assert abs(sum(h.budget for h in m.houses) - before - grid_money) < 1e-9
