"""The part that remembers: fresh runs match the reference loop, resumed runs match both."""

import json

import numpy as np
import pytest

from lab08_core import InventoryEnv, ShopParams, run_q_learning
from shoplearn import checkpoint
from shoplearn.learners import epsilon_greedy, q_update
from shoplearn.trainer import GAMMA, Settings, Trainer


def reference_table(s: Settings, days: int) -> np.ndarray:
    """The table inside ``run_q_learning``, caught through the update function it calls."""
    seen = {}

    def spy(q, *args):
        seen["q"] = q
        q_update(q, *args)

    run_q_learning(ShopParams(order_fixed_cost=s.fee), GAMMA, days, s.seed, epsilon_greedy, spy,
                   s.alpha, s.half_life, s.epsilon)
    return seen["q"]


def trained(settings: Settings, days: int) -> Trainer:
    trainer = Trainer(settings)
    trainer.train(days)
    return trainer


@pytest.mark.parametrize("settings", [
    Settings(0, 0), Settings(200, 3),
    Settings(200, 1, alpha=1.0, half_life=float("inf"), epsilon=1.0),
    Settings(50, 2, alpha=0.3, half_life=7.5, epsilon=0.0),
])
@pytest.mark.parametrize("days", [1, 100, 1234])
def test_fresh_training_equals_the_supplied_loop(settings, days):
    assert trained(settings, days).q.tobytes() == reference_table(settings, days).tobytes()


@pytest.mark.parametrize("parts", [(1, 1), (99, 1), (100, 100), (101, 250), (37, 63, 1, 400)])
@pytest.mark.parametrize("half_life", [50.0, float("inf")])
def test_resuming_equals_one_long_run(tmp_path, parts, half_life):
    settings = Settings(200, 5, half_life=half_life)
    file = tmp_path / "a.ckpt.json"
    checkpoint.save(trained(settings, parts[0]), file)
    for days in parts[1:]:
        trainer = checkpoint.load(file)
        trainer.train(days)
        checkpoint.save(trainer, file)
    whole = tmp_path / "b.ckpt.json"
    checkpoint.save(trained(settings, sum(parts)), whole)
    assert file.read_bytes() == whole.read_bytes()  # table, visits and both random streams


def test_resuming_does_not_replay_earlier_days(tmp_path, monkeypatch):
    file = tmp_path / "a.ckpt.json"
    checkpoint.save(trained(Settings(0, 0), 500), file)
    steps = []
    original = InventoryEnv.step
    monkeypatch.setattr(InventoryEnv, "step",
                        lambda env, order: steps.append(order) or original(env, order))
    checkpoint.load(file).train(7)
    assert len(steps) == 7


def test_checkpoint_is_standard_json(tmp_path):
    file = tmp_path / "a.ckpt.json"
    checkpoint.save(trained(Settings(0, 0, half_life=float("inf")), 10), file)

    def reject(name):
        raise AssertionError(f"{name} is not standard JSON")

    json.loads(file.read_text(), parse_constant=reject)
