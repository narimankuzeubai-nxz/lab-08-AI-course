"""The three learning functions of Lab 07."""

from __future__ import annotations

import numpy as np


def bellman_backup(p_next: np.ndarray, reward: np.ndarray, mask: np.ndarray,
                   v: np.ndarray, gamma: float) -> np.ndarray:
    """One-step lookahead ``R[s, a] + gamma * sum_s2 P[a, s, s2] * v[s2]``.

    Orders that do not fit (``mask`` is False) get ``-inf`` so that a max never picks them.
    """
    q = reward + gamma * np.einsum("ast,t->sa", p_next, v)
    return np.where(mask, q, -np.inf)


def epsilon_greedy(q: np.ndarray, state: int, epsilon: float, mask: np.ndarray,
                   rng: np.random.Generator) -> int:
    """With probability ``epsilon`` a uniformly random legal order, otherwise the best one.

    Ties between best orders go to the smaller order.
    """
    if rng.random() < epsilon:
        legal = np.flatnonzero(mask[state])
        return int(legal[rng.integers(len(legal))])
    return int(np.where(mask[state], q[state], -np.inf).argmax())


def q_update(q: np.ndarray, state: int, action: int, reward: float, next_state: int,
             alpha: float, gamma: float, mask: np.ndarray) -> None:
    """Move ``q[state, action]`` in place a step ``alpha`` towards the Q-learning target.

    The target always bootstraps: the shop has no terminal state, episodes are only truncated.
    """
    target = reward + gamma * q[next_state][mask[next_state]].max()
    q[state, action] += alpha * (target - q[state, action])
