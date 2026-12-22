"""The nightly steps, run through the command line.

Each step is its own process, so the scheduler loads neither pipeline and a failed build
or a failed evaluation gate shows up as a non-zero exit.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable
from datetime import UTC, datetime

Runner = Callable[..., object]


def build_index(run: Runner = subprocess.run) -> str:
    """Built beside the live version. It goes live only if the evaluation passes. Unchanged
    text keeps its live vector: embedding the whole corpus takes hours without a GPU."""
    name = f"nightly-{datetime.now(UTC):%Y%m%d-%H%M%S}"
    run(
        ["docintel", "index", "build", "--version", name, "--no-current", "--reuse-live"],
        check=True,
    )
    return name


def nightly_eval(version: str, run: Runner = subprocess.run) -> None:
    run(["docintel", "eval", "nightly", "--version", version, "--promote"], check=True)
