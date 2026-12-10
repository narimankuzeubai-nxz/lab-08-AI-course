# shoplearn — a shop manager that remembers what it learned

A one-product shop decides every morning how many units to order. `shoplearn` learns an ordering policy by
tabular Q-learning, saves **everything** it needs to continue to a checkpoint file, and carries on in a later
session exactly where it stopped: training A days and resuming for B days gives the same table, bit for bit,
as A + B days in one go.

Lab 08 of *Content: Reinforcement Learning*, Narxoz University. Design decisions are in [DESIGN.md](DESIGN.md).

## Install

You need git and [uv](https://docs.astral.sh/uv/getting-started/installation/). uv fetches Python 3.12 itself
if you do not have it.

```
git clone https://github.com/narimankuzeubai-nxz/lab-08-AI-course
cd lab-08-AI-course
uv sync
```

## Train, stop, continue, evaluate

```
uv run python -m shoplearn train --fee 200 --days 20000 --seed 0 --out policy.ckpt.json
uv run python -m shoplearn train --fee 200 --days 30000 --seed 0 --resume policy.ckpt.json --out policy.ckpt.json
uv run python -m shoplearn evaluate policy.ckpt.json
```

The last command prints one JSON object (wrapped here for reading):

```json
{"days_trained": 50000, "fee": 200, "seed": 0,
 "score": 6006.553309045133, "optimum": 6065.478214693592, "regret": 58.92490564845957,
 "policy": [5, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0],
 "q_sha256": "d38d8b2087c59713482254a7a1befb9d666225f46e4226e8b673c30a5455cea7"}
```

`policy[s]` is the order for `s` units on the shelf; `regret` is what the policy loses against the optimum, in
tenge. `train` also takes `--alpha` (default 0.5), `--half-life` (50, `inf` allowed) and `--epsilon` (0.2).
On a resume the saved values apply; a setting that contradicts the checkpoint is an error.

## Compare the three routes

```
uv run python -m shoplearn compare --fee 200 --days 3000 --n-seeds 3
```

prints the regret of the order-up-to sweep, value iteration and Q-learning as one JSON object.

## Run the tests

```
uv run pytest
```

The same tests run on GitHub on every push (`.github/workflows/tests.yml`).

## Layout

| Path | What it is |
|---|---|
| `lab08_core.py` | the shop and the scoring harness, supplied with the lab, unchanged |
| `shoplearn/learners.py` | Bellman backup, epsilon-greedy choice, Q-learning update |
| `shoplearn/trainer.py` | the resumable training loop and its state |
| `shoplearn/checkpoint.py` | writing and checking checkpoint files |
| `shoplearn/reports.py` | what `evaluate` and `compare` print |
| `shoplearn/__main__.py` | the command line |
| `tests/` | learners, resuming, command line |
