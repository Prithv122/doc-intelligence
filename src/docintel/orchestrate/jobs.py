"""The nightly steps, run through the command line.

Each step is its own process, so the scheduler loads neither pipeline and a failed build
or a failed evaluation gate shows up as a non-zero exit.
"""

from __future__ import annotations

import subprocess
from collections.abc import Callable

Runner = Callable[..., object]


def build_index(run: Runner = subprocess.run) -> None:
    run(["docintel", "index", "build"], check=True)


def nightly_eval(run: Runner = subprocess.run) -> None:
    run(["docintel", "eval", "nightly"], check=True)
