"""The JSON objects that ``evaluate`` and ``compare`` print."""

from __future__ import annotations

import hashlib
from typing import Any

import numpy as np

from lab08_core import (
    ShopParams, compare_strategies, greedy_policy, run_value_iteration, score_policy,
)
from shoplearn.learners import bellman_backup, epsilon_greedy, q_update
from shoplearn.trainer import GAMMA, Trainer


def q_sha256(q: np.ndarray) -> str:
    """Fingerprint of a table, equal only for bit-identical tables."""
    return hashlib.sha256(np.ascontiguousarray(q, dtype="<f8").tobytes()).hexdigest()


def evaluate(trainer: Trainer) -> dict[str, Any]:
    """Score the greedy policy of a trained table against the optimum."""
    params = ShopParams(order_fixed_cost=trainer.settings.fee)
    policy = greedy_policy(trainer.q, trainer.mask)
    score = score_policy(params, policy, GAMMA)
    optimum = run_value_iteration(params, GAMMA, bellman_backup).score
    return {
        "days_trained": trainer.days_trained,
        "fee": trainer.settings.fee,
        "seed": trainer.settings.seed,
        "score": score,
        "optimum": optimum,
        "regret": optimum - score,
        "policy": policy.probs.argmax(axis=1).tolist(),
        "q_sha256": q_sha256(trainer.q),
    }


def compare(fee: int, days: int, n_seeds: int) -> dict[str, Any]:
    """Run the three routes of Lab 07 on one shop, seeds ``0 .. n_seeds - 1``."""
    result = compare_strategies(
        ShopParams(order_fixed_cost=fee), GAMMA, backup=bellman_backup,
        choose_action=epsilon_greedy, update=q_update, q_steps=days, seeds=tuple(range(n_seeds)))
    keys = ("route", "runs", "regret_mean", "score_sd")
    return {"fee": fee, "days": days, "n_seeds": n_seeds, "optimum": result.optimum,
            "routes": [{key: row[key] for key in keys} for row in result.rows()]}
