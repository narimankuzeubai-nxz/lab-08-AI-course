"""The program as a user sees it: separate processes, exit codes, stdout and stderr."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
TRAIN = ["train", "--fee", "200", "--seed", "1"]


def run(*args):
    return subprocess.run([sys.executable, "-m", "shoplearn", *map(str, args)],
                          cwd=ROOT, capture_output=True, text=True, timeout=120)


def assert_fails(result, *words):
    assert result.returncode != 0
    assert result.stdout == ""
    assert "Traceback" not in result.stderr
    for word in words:
        assert word in result.stderr


@pytest.fixture
def saved(tmp_path):
    file = tmp_path / "saved.ckpt.json"
    assert run(*TRAIN, "--days", 150, "--out", file).returncode == 0
    return file


def test_sessions_in_separate_processes_equal_one_run(tmp_path, saved):
    whole = tmp_path / "whole.ckpt.json"
    run(*TRAIN, "--days", 400, "--out", whole)
    assert run(*TRAIN, "--days", 250, "--resume", saved, "--out", saved).returncode == 0
    assert saved.read_bytes() == whole.read_bytes()


def test_evaluate_prints_one_json_object(saved):
    result = run("evaluate", saved)
    assert result.returncode == 0
    report = json.loads(result.stdout)
    assert (report["days_trained"], report["fee"], report["seed"]) == (150, 200, 1)
    assert report["regret"] == report["optimum"] - report["score"] >= -1e-6
    assert len(report["policy"]) == 11
    assert all(0 <= order <= 10 - stock for stock, order in enumerate(report["policy"]))
    assert len(report["q_sha256"]) == 64


def test_compare_reports_the_three_routes():
    result = run("compare", "--fee", 200, "--days", 300, "--n-seeds", 2)
    assert result.returncode == 0
    report = json.loads(result.stdout)
    assert (report["fee"], report["days"], report["n_seeds"]) == (200, 300, 2)
    assert [(r["route"], r["runs"]) for r in report["routes"]] == [
        ("order-up-to sweep", 2), ("value iteration", 1), ("Q-learning", 2)]
    assert report["routes"][1]["regret_mean"] == 0.0


@pytest.mark.parametrize(("option", "value"), [
    ("--fee", "-1"), ("--fee", "1.5"), ("--days", "0"), ("--seed", "-1"), ("--seed", "x"),
    ("--alpha", "0"), ("--alpha", "1.1"), ("--alpha", "nan"), ("--half-life", "0"),
    ("--half-life", "nan"), ("--epsilon", "-0.1"), ("--epsilon", "1.1"), ("--epsilon", "nan"),
])
def test_argument_out_of_range(tmp_path, option, value):
    out = tmp_path / "out.ckpt.json"
    assert_fails(run(*TRAIN, "--days", 5, "--out", out, option, value), option)
    assert not out.exists()


@pytest.mark.parametrize("missing", ["--fee", "--days", "--seed", "--out"])
def test_missing_argument(tmp_path, missing):
    values = {"--fee": 0, "--days": 5, "--seed": 0, "--out": tmp_path / "out.ckpt.json"}
    del values[missing]
    assert_fails(run("train", *(x for pair in values.items() for x in pair)), missing)
    assert list(tmp_path.iterdir()) == []


def test_compare_needs_two_seeds():
    assert_fails(run("compare", "--fee", 0, "--days", 5, "--n-seeds", 1), "--n-seeds")


def _edit(change):
    def damage(text):
        document = json.loads(text)
        change(document)
        return json.dumps(document)
    return damage


@pytest.mark.parametrize(("damage", "word"), [
    (lambda text: "", "damaged"),
    (lambda text: text[: len(text) // 2], "damaged"),
    (lambda text: text[:-1], "damaged"),
    (lambda text: "[]", "not a shoplearn checkpoint"),
    (_edit(lambda d: d.update(version=2)), "version 2"),
    (_edit(lambda d: d["body"]["state"]["q"][0].__setitem__(0, 1.0)), "checksum"),
    (_edit(lambda d: d.pop("body")), "damaged"),
])
def test_bad_checkpoint(tmp_path, saved, damage, word):
    bad, out = tmp_path / "bad.ckpt.json", tmp_path / "out.ckpt.json"
    bad.write_text(damage(saved.read_text()))
    assert_fails(run("evaluate", bad), word)
    assert_fails(run(*TRAIN, "--days", 5, "--resume", bad, "--out", out), word)
    assert not out.exists()


def test_missing_checkpoint(tmp_path):
    out = tmp_path / "out.ckpt.json"
    assert_fails(run("evaluate", tmp_path / "none"), "No such file")
    assert_fails(run(*TRAIN, "--days", 5, "--resume", tmp_path / "none", "--out", out), "none")
    assert not out.exists()


@pytest.mark.parametrize(("option", "value"), [
    ("--fee", 0), ("--seed", 2), ("--alpha", 0.4), ("--half-life", "inf"), ("--epsilon", 0.1)])
def test_resume_with_other_settings_leaves_the_file_alone(saved, option, value):
    before = saved.read_bytes()
    result = run(*TRAIN, "--days", 5, "--resume", saved, "--out", saved, option, value)
    assert_fails(result, option, "does not match")
    assert saved.read_bytes() == before


def test_out_in_a_missing_directory(tmp_path):
    out = tmp_path / "no" / "out"
    assert_fails(run(*TRAIN, "--days", 5, "--out", out), "cannot write")
