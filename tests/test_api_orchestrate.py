from __future__ import annotations

from subprocess import CalledProcessError, CompletedProcess

import pytest

from docintel.index_format import validate_version
from docintel.orchestrate import jobs


def test_jobs_run_the_cli_and_fail_loudly():
    calls = []

    def run(args, check):
        calls.append((args, check))
        return CompletedProcess(args, 0)

    name = jobs.build_index(run=run)
    jobs.nightly_eval(name, run=run)
    built, checked = (c[0] for c in calls)
    assert built[1:3] == ["index", "build"] and {"--no-current", "--reuse-live"} <= set(built)
    assert built[built.index("--version") + 1] == name == validate_version(name)
    assert checked[1:] == ["eval", "nightly", "--version", name, "--promote"]
    assert all(check for _, check in calls)

    def failing(args, check):
        raise CalledProcessError(1, args)

    with pytest.raises(CalledProcessError):
        jobs.nightly_eval("v2", run=failing)


def test_dagster_definitions():
    pytest.importorskip("dagster")
    from docintel.orchestrate.definitions import defs

    daily = defs.get_schedule_def("daily_refresh")
    assert (daily.cron_schedule, daily.execution_timezone) == ("0 2 * * *", "UTC")
    assert daily.default_status.value == "RUNNING"  # Dagster's default is to never fire
