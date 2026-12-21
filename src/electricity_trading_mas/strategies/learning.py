"""Learnable pricing: tabular Q-learning and Roth–Erev over a few price margins.

Both pick a margin of the spread from ``levels`` (default 0, 0.2, ..., 0.8).
The reward is the share of the spread gained over the grid per kWh ordered,
so it lies in [0, 1]. With ``learning = False`` the best known margin is used
and nothing is updated (evaluation).
"""

from collections.abc import Mapping
from typing import Any

import numpy as np

from electricity_trading_mas.market.clearing import Side
from electricity_trading_mas.strategies.base import Observation, StepResult, register
from electricity_trading_mas.strategies.pricing import MarginStrategy, surplus_share

SIDES: dict[Side, int] = {"buy": 0, "sell": 1}


class _Learner(MarginStrategy):
    def __init__(self, params: Mapping[str, Any], rng: np.random.Generator) -> None:
        super().__init__()
        self.rng = rng
        self.levels = np.asarray(params.get("levels", [0.0, 0.2, 0.4, 0.6, 0.8]))
        self.learning = bool(params.get("learning", True))
        self.action: int | None = None

    def choose(self, side: Side, obs: Observation) -> int:
        """Return the index of the margin to use."""
        raise NotImplementedError

    def learn(self, reward: float) -> None:
        """Update from the reward of the last chosen action."""
        raise NotImplementedError

    def margin(self, side: Side, obs: Observation) -> float:
        """Choose a margin level and remember it."""
        self.action = self.choose(side, obs)
        return float(self.levels[self.action])

    def on_result(self, result: StepResult) -> None:
        """Learn from the gain of the last order."""
        o, obs = self.last, self.last_obs
        if o is None or obs is None or self.action is None:
            return
        reward = surplus_share(o, result, obs.retail_price, obs.feed_in_price)
        if self.learning:
            self.learn(reward)


@register("q_learning")
class QLearning(_Learner):
    """Tabular Q-learning; state = 6-hour block, side, last order filled.

    Params: ``alpha``, ``gamma`` (discount), ``epsilon`` (exploration), ``levels``,
    ``learning``.
    """

    def __init__(self, params: Mapping[str, Any], rng: np.random.Generator) -> None:
        super().__init__(params, rng)
        self.alpha = float(params.get("alpha", 0.1))
        self.gamma = float(params.get("gamma", 0.9))
        self.epsilon = float(params.get("epsilon", 0.1))
        self.q = np.zeros((4, 2, 2, len(self.levels)))
        self.filled = 0
        self.pending: tuple[tuple[int, int, int], int, float] | None = None

    def _state(self, side: Side, hour: int, filled: int) -> tuple[int, int, int]:
        return hour // 6, SIDES[side], filled

    def _greedy(self, state: tuple[int, int, int]) -> int:
        return int(np.argmax(self.q[state]))

    def choose(self, side: Side, obs: Observation) -> int:
        """Bootstrap the last update with this state, then act epsilon-greedily."""
        state = self._state(side, obs.timestamp.hour, self.filled)
        if self.pending is not None and self.learning:
            s, a, r = self.pending
            target = r + self.gamma * float(self.q[state].max())
            self.q[s][a] += self.alpha * (target - self.q[s][a])
        self.pending = None
        self.state = state
        if self.learning and self.rng.random() < self.epsilon:
            return int(self.rng.integers(len(self.levels)))
        return self._greedy(state)

    def learn(self, reward: float) -> None:
        """Keep the transition until the next state is known."""
        assert self.action is not None
        self.pending = (self.state, self.action, reward)

    def on_result(self, result: StepResult) -> None:
        """Learn and remember whether the order was filled."""
        super().on_result(result)
        self.filled = int(result.fill is not None and result.fill.quantity > 0)

    def day_ahead_margin(self, side: Side, hour: int) -> float:
        """Best known margin for the hour, as if the last order was filled."""
        return float(self.levels[self._greedy(self._state(side, hour, 1))])


@register("roth_erev")
class RothErev(_Learner):
    """Modified Roth–Erev reinforcement (Nicolaisen et al. 2001), per side.

    Params: ``recency``, ``experimentation``, ``initial`` propensity, ``levels``,
    ``learning``.
    """

    def __init__(self, params: Mapping[str, Any], rng: np.random.Generator) -> None:
        super().__init__(params, rng)
        self.recency = float(params.get("recency", 0.1))
        self.experimentation = float(params.get("experimentation", 0.2))
        initial = float(params.get("initial", 0.1))
        self.propensity = np.full((2, len(self.levels)), initial)
        self.side: Side = "buy"

    def choose(self, side: Side, obs: Observation) -> int:
        """Sample a level in proportion to its propensity (best one when frozen)."""
        self.side = side
        q = self.propensity[SIDES[side]]
        if not self.learning:
            return int(np.argmax(q))
        total = q.sum()
        p = q / total if total > 0 else np.full(len(q), 1 / len(q))
        return int(self.rng.choice(len(q), p=p))

    def learn(self, reward: float) -> None:
        """Decay all propensities and reinforce the chosen level."""
        assert self.action is not None
        q = self.propensity[SIDES[self.side]]
        n, e = len(q), self.experimentation
        gain = q * e / (n - 1) if n > 1 else np.zeros(n)
        gain[self.action] = reward * (1 - e)
        q[:] = (1 - self.recency) * q + gain

    def day_ahead_margin(self, side: Side, hour: int) -> float:
        """Best known margin for the side."""
        return float(self.levels[int(np.argmax(self.propensity[SIDES[side]]))])
