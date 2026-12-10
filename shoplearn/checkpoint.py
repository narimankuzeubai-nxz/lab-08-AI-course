"""Checkpoints: one JSON file with a format version and a checksum, written atomically."""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

from shoplearn.errors import ShopLearnError
from shoplearn.trainer import Settings, Trainer

FORMAT = "shoplearn-checkpoint"
VERSION = 1


def _digest(body: Any) -> str:
    """SHA-256 of the canonical JSON text of ``body``."""
    text = json.dumps(body, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


def check_writable(path: Path) -> None:
    """Fail before training, not after it, when ``path`` clearly cannot be written."""
    if path.is_dir():
        raise ShopLearnError(f"cannot write {path}: it is a directory")
    if not path.parent.is_dir():
        raise ShopLearnError(f"cannot write {path}: no such directory {path.parent}")


def save(trainer: Trainer, path: Path) -> None:
    """Write the checkpoint to a temporary file, then move it over ``path`` in one step.

    A crash in the middle leaves the previous checkpoint untouched.
    """
    s = trainer.settings
    body = {
        "settings": {
            "fee": s.fee, "seed": s.seed, "alpha": s.alpha, "epsilon": s.epsilon,
            # Standard JSON has no infinity, so it is stored as a string.
            "half_life": "inf" if math.isinf(s.half_life) else s.half_life,
        },
        "state": trainer.get_state(),
    }
    document = {"format": FORMAT, "version": VERSION, "sha256": _digest(body), "body": body}
    target = Path(os.path.realpath(path))
    temporary = target.with_name(f"{target.name}.{os.getpid()}.tmp")
    try:
        with open(temporary, "w", encoding="utf-8") as file:
            json.dump(document, file, allow_nan=False)
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary, target)
    except OSError as exc:
        temporary.unlink(missing_ok=True)
        raise ShopLearnError(f"cannot write {path}: {exc.strerror}") from exc


def load(path: Path) -> Trainer:
    """Read a checkpoint back into a trainer ready for its next day.

    Raises:
        ShopLearnError: If the file is missing, damaged or of another format version.
    """
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ShopLearnError(f"cannot read checkpoint {path}: {exc.strerror}") from exc
    except (ValueError, RecursionError) as exc:
        raise ShopLearnError(f"checkpoint {path} is damaged: not valid JSON") from exc
    if not isinstance(document, dict) or document.get("format") != FORMAT:
        raise ShopLearnError(f"{path} is not a shoplearn checkpoint")
    version = document.get("version")
    if type(version) is not int or version != VERSION:
        raise ShopLearnError(f"checkpoint {path} has format version {version!r}; "
                             f"this program reads version {VERSION}")
    body = document.get("body")
    if document.get("sha256") != _digest(body):
        raise ShopLearnError(f"checkpoint {path} is damaged: its checksum does not match")
    try:
        saved = dict(body["settings"])
        saved["half_life"] = float(saved["half_life"])
        return Trainer.from_state(Settings(**saved), body["state"])
    except (KeyError, IndexError, TypeError, ValueError, OverflowError) as exc:
        raise ShopLearnError(f"checkpoint {path} is damaged: {exc}") from exc
