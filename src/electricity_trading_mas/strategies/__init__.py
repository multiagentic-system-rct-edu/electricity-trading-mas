"""Strategy slot: what a house sees, what it may do, and the registry."""

from electricity_trading_mas.strategies import passive as passive
from electricity_trading_mas.strategies.base import (
    Action,
    Observation,
    StepResult,
    Strategy,
    StrategyFactory,
    make_strategy,
    register,
)

__all__ = [
    "Action",
    "Observation",
    "StepResult",
    "Strategy",
    "StrategyFactory",
    "make_strategy",
    "register",
]
