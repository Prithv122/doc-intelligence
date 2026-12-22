"""Replacing a small file so that a reader sees the old content or the new, never half."""

from __future__ import annotations

import os
import time
import uuid
from collections.abc import Callable
from pathlib import Path


def retry_while_busy[T](action: Callable[[], T], attempts: int = 100) -> T:
    """Windows refuses to rename over, or read, a file another handle holds for a moment."""
    for _ in range(attempts - 1):
        try:
            return action()
        except PermissionError:
            time.sleep(0.01)
    return action()


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        tmp.write_bytes(data)
        retry_while_busy(lambda: os.replace(tmp, path))
    finally:
        tmp.unlink(missing_ok=True)
