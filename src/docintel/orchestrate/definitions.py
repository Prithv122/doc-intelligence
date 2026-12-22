"""Dagster view of the nightly steps: `dagster dev -m docintel.orchestrate.definitions`."""

import dagster as dg

from . import jobs


@dg.asset
def search_index() -> None:
    jobs.build_index()


@dg.asset(deps=[search_index])
def nightly_evaluation() -> None:
    jobs.nightly_eval()


daily = dg.ScheduleDefinition(
    name="daily_refresh",
    target=[search_index, nightly_evaluation],
    cron_schedule="0 2 * * *",
)

defs = dg.Definitions(assets=[search_index, nightly_evaluation], schedules=[daily])
