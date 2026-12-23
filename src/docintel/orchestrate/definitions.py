"""Dagster view of the nightly steps: `dagster dev -m docintel.orchestrate.definitions`."""

import dagster as dg

from . import jobs


@dg.asset
def search_index() -> str:
    """The name of the version built, so the check looks at that one and no other."""
    return jobs.build_index()


@dg.asset
def nightly_evaluation(search_index: str) -> None:
    jobs.nightly_eval(search_index)


daily = dg.ScheduleDefinition(
    name="daily_refresh",
    target=[search_index, nightly_evaluation],
    cron_schedule="0 2 * * *",
    execution_timezone="UTC",
    # Dagster leaves a schedule off until someone switches it on in its web page.
    default_status=dg.DefaultScheduleStatus.RUNNING,
)

defs = dg.Definitions(assets=[search_index, nightly_evaluation], schedules=[daily])
