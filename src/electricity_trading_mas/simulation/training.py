"""Training before a run: learners trade over earlier days, then are frozen."""

from datetime import timedelta

import numpy as np

from electricity_trading_mas.analytics.log import StepLog
from electricity_trading_mas.config import SimConfig
from electricity_trading_mas.simulation.model import EnergyMarketModel
from electricity_trading_mas.strategies import Learner, Strategy, make_strategy


def pretrain(config: SimConfig) -> tuple[dict[int, Strategy], StepLog | None]:
    """Run ``run.train_days`` days before ``run.start`` with the same seed.

    Skipped without learning strategies. Same seed gives the same houses and
    strategy assignment. Returns the
    learning strategies by house id, frozen for evaluation, and the training log.
    """
    days = config.run.train_days
    rng = np.random.default_rng(0)
    learners = any(
        isinstance(make_strategy(s.name, s.params, rng), Learner)
        for s in config.strategies
    )
    if days == 0 or not learners:
        return {}, None
    run = config.run.model_copy(
        update={"start": config.run.start - timedelta(days=days), "days": days}
    )
    output = config.output.model_copy(
        update={"run_id": f"{config.output.run_id or 'run'}-train"}
    )
    model = EnergyMarketModel(config.model_copy(update={"run": run, "output": output}))
    log = model.run()
    out: dict[int, Strategy] = {}
    for h in model.houses:
        if isinstance(h.strategy, Learner):
            h.strategy.learning = False
            out[h.spec.id] = h.strategy
    return out, log
