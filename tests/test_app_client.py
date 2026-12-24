"""The web app's calls while the API is still loading its index and model."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

httpx = pytest.importorskip("httpx")
sys.path.insert(0, str(Path(__file__).parents[1] / "app"))

import ui_client  # noqa: E402


def client(replies: list):
    def handler(request):
        return replies.pop(0) if len(replies) > 1 else replies[0]

    return ui_client.Api(httpx.Client(base_url="http://x", transport=httpx.MockTransport(handler)))


def starting():
    return httpx.Response(503, headers={"Retry-After": "5"})


def test_a_question_waits_for_the_service_to_finish_starting(monkeypatch):
    waits = []
    monkeypatch.setattr(ui_client.time, "sleep", waits.append)
    api = client([starting(), starting(), httpx.Response(200, json={"passages": []})])
    assert api.query("t", question="x") == {"passages": []}
    assert waits == [5, 5]


def test_waiting_ends(monkeypatch):
    monkeypatch.setattr(ui_client, "START_UP_SECONDS", 0)
    with pytest.raises(ui_client.StillStarting, match="still starting"):
        client([starting()]).query("t", question="x")


def test_other_failures_are_not_retried(monkeypatch):
    monkeypatch.setattr(ui_client.time, "sleep", lambda s: pytest.fail("retried"))
    with pytest.raises(ui_client.ApiError, match="Reference"):
        client([httpx.Response(503)]).query("t", question="x")
