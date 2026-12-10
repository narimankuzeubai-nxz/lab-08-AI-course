"""Command line: ``python -m shoplearn train | evaluate | compare``."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path

from shoplearn import checkpoint, reports
from shoplearn.errors import ShopLearnError
from shoplearn.trainer import Settings, Trainer


def _number(kind: type, allowed: Callable[[float], bool], rule: str) -> Callable[[str], float]:
    """An argparse type: a ``kind`` for which ``allowed`` holds; ``rule`` says so in words."""
    def parse(text: str) -> float:
        try:
            value = kind(text)
        except ValueError:
            value = None
        if value is None or not allowed(value):  # NaN fails every comparison, so it ends here
            raise argparse.ArgumentTypeError(f"{text!r} is not {rule}")
        return value
    return parse


NON_NEGATIVE = _number(int, lambda x: x >= 0, "an integer >= 0")
POSITIVE = _number(int, lambda x: x >= 1, "an integer >= 1")
AT_LEAST_TWO = _number(int, lambda x: x >= 2, "an integer >= 2")
ALPHA = _number(float, lambda x: 0 < x <= 1, "a number in (0, 1]")
HALF_LIFE = _number(float, lambda x: x > 0, "a number > 0 (or inf)")
EPSILON = _number(float, lambda x: 0 <= x <= 1, "a number in [0, 1]")


def build_parser() -> argparse.ArgumentParser:
    """The three commands and their arguments."""
    parser = argparse.ArgumentParser(prog="python -m shoplearn", allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)

    train = commands.add_parser("train", allow_abbrev=False, help="train, or continue training")
    train.add_argument("--fee", type=NON_NEGATIVE, required=True, help="delivery fee")
    train.add_argument("--days", type=POSITIVE, required=True, help="days to train in this run")
    train.add_argument("--seed", type=NON_NEGATIVE, required=True, help="seed of the run")
    train.add_argument("--out", type=Path, required=True, help="checkpoint to write")
    train.add_argument("--resume", type=Path, help="checkpoint to continue from")
    # No argparse default: a resume must tell "not given" from "given".
    train.add_argument("--alpha", type=ALPHA, help="first step size (default 0.5)")
    train.add_argument("--half-life", type=HALF_LIFE,
                       help="step-size half-life in visits (default 50)")
    train.add_argument("--epsilon", type=EPSILON, help="exploration (default 0.2)")
    train.set_defaults(run=run_train)

    evaluate = commands.add_parser("evaluate", allow_abbrev=False, help="score a checkpoint")
    evaluate.add_argument("file", type=Path, metavar="FILE")
    evaluate.set_defaults(run=lambda args: _print_json(
        reports.evaluate(checkpoint.load(args.file))))

    compare = commands.add_parser("compare", allow_abbrev=False, help="compare three routes")
    compare.add_argument("--fee", type=NON_NEGATIVE, required=True, help="delivery fee")
    compare.add_argument("--days", type=POSITIVE, required=True, help="days for Q-learning")
    compare.add_argument("--n-seeds", type=AT_LEAST_TWO, required=True, help="seeds 0..K-1")
    compare.set_defaults(run=lambda args: _print_json(
        reports.compare(args.fee, args.days, args.n_seeds)))
    return parser


def run_train(args: argparse.Namespace) -> None:
    """Start or continue a learner, then save it."""
    names = ("fee", "seed", "alpha", "half_life", "epsilon")
    given = {name: getattr(args, name) for name in names if getattr(args, name) is not None}
    checkpoint.check_writable(args.out)
    if args.resume is None:
        trainer = Trainer(Settings(**given))
    else:
        trainer = checkpoint.load(args.resume)
        for name, value in given.items():
            saved = getattr(trainer.settings, name)
            if value != saved:
                raise ShopLearnError(f"--{name.replace('_', '-')} {value} does not match "
                                     f"the checkpoint, which was trained with {saved}")
    trainer.train(args.days)
    checkpoint.save(trainer, args.out)
    print(f"trained {args.days} days ({trainer.days_trained} in total), saved {args.out}",
          file=sys.stderr)


def _print_json(report: dict) -> None:
    print(json.dumps(report, allow_nan=False))


def main(argv: list[str] | None = None) -> int:
    """Run one command and return the exit code."""
    args = build_parser().parse_args(argv)
    try:
        args.run(args)
    except ShopLearnError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except OverflowError:
        print("error: a number on the command line is too large to compute with", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
