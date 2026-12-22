from __future__ import annotations

from subprocess import CalledProcessError, CompletedProcess

import pytest

from docintel.orchestrate import jobs


def test_jobs_run_the_cli_and_fail_loudly():
    calls = []

    def run(args, check):
        calls.append((args, check))
        return CompletedProcess(args, 0)

    jobs.build_index(run=run)
    jobs.nightly_eval(run=run)
    assert [c[0][-2:] for c in calls] == [["index", "build"], ["eval", "nightly"]]
    assert all(check for _, check in calls)

    def failing(args, check):
        raise CalledProcessError(1, args)

    with pytest.raises(CalledProcessError):
        jobs.nightly_eval(run=failing)


def test_dagster_definitions():
    pytest.importorskip("dagster")
    from docintel.orchestrate.definitions import defs

    assert defs.get_schedule_def("daily_refresh").cron_schedule == "0 2 * * *"
