"""Q-learning as a resumable object: the loop of ``run_q_learning``, with its state exposed."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from lab08_core import InventoryEnv, ShopParams, legal_mask
from shoplearn.learners import epsilon_greedy, q_update

GAMMA = 0.95


@dataclass(frozen=True)
class Settings:
    """Everything the user chooses once and that must not change between sessions."""

    fee: int
    seed: int
    alpha: float = 0.5
    half_life: float = 50.0
    epsilon: float = 0.2


class Trainer:
    """A learner in its shop. ``train`` may be called again and again, in any session."""

    def __init__(self, settings: Settings) -> None:
        """Start from nothing, seeded exactly as ``run_q_learning`` does it."""
        self.settings = settings
        params = ShopParams(order_fixed_cost=settings.fee)
        env_seed, agent_seed = np.random.SeedSequence(settings.seed).spawn(2)
        self.mask = legal_mask(params)
        self.q = np.where(self.mask, 0.0, -np.inf)
        self.visits = np.zeros(self.mask.shape, dtype=np.int64)
        self.days_trained = 0
        self._agent_rng = np.random.default_rng(agent_seed)
        self._env = InventoryEnv(params)
        self._stock, _ = self._env.reset(seed=env_seed)

    def train(self, days: int) -> None:
        """Live ``days`` more days in the shop, learning from each of them."""
        s = self.settings
        for _ in range(days):
            stock = self._stock
            order = epsilon_greedy(self.q, stock, s.epsilon, self.mask, self._agent_rng)
            next_stock, reward, terminated, truncated, _ = self._env.step(order)
            step = s.alpha / (1.0 + float(self.visits[stock, order]) / s.half_life)
            self.visits[stock, order] += 1
            q_update(self.q, stock, order, reward, next_stock, step, GAMMA, self.mask)
            if terminated or truncated:
                next_stock, _ = self._env.reset()  # no seed: the demand stream goes on
            self._stock = next_stock
        self.days_trained += days

    def get_state(self) -> dict[str, Any]:
        """What the next day depends on, as plain JSON values (legal orders only)."""
        return {
            "days_trained": self.days_trained,
            "q": [row[ok].tolist() for row, ok in zip(self.q, self.mask, strict=True)],
            "visits": [row[ok].tolist() for row, ok in zip(self.visits, self.mask, strict=True)],
            "env": self._env.get_state(),
            "agent_rng": self._agent_rng.bit_generator.state,
        }

    @classmethod
    def from_state(cls, settings: Settings, state: dict[str, Any]) -> Trainer:
        """Rebuild a trainer from ``get_state``.

        Raises:
            ValueError, KeyError, TypeError: If ``state`` is not a value of ``get_state``.
        """
        trainer = cls(settings)
        days = state["days_trained"]
        if type(days) is not int or days < 1:
            raise ValueError("days_trained must be a positive integer")
        for stock, ok in enumerate(trainer.mask):
            trainer.q[stock, ok] = _row(state["q"][stock], int(ok.sum()), float)
            trainer.visits[stock, ok] = _row(state["visits"][stock], int(ok.sum()), np.int64)
        if not np.isfinite(trainer.q[trainer.mask]).all():
            raise ValueError("the table holds a value that is not finite")
        if (trainer.visits < 0).any() or trainer.visits.sum() != days:
            raise ValueError("the visit counts do not add up to days_trained")
        trainer._env.set_state(state["env"])
        if state["env"]["stock"] is None or state["env"]["rng"] is None:
            raise ValueError("the shop was never started")
        trainer._stock = state["env"]["stock"]
        trainer._agent_rng.bit_generator.state = state["agent_rng"]
        trainer.days_trained = days
        return trainer


def _row(values: Any, length: int, dtype: type) -> np.ndarray:
    """``values`` as a vector of exactly ``length`` numbers (no silent broadcasting)."""
    row = np.asarray(values, dtype=dtype)
    if row.shape != (length,):
        raise ValueError(f"expected a row of {length} numbers, got shape {row.shape}")
    return row
