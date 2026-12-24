"""HTTP calls to the API. The web app has no other way to reach data."""

from __future__ import annotations

import logging
import time

import httpx

log = logging.getLogger(__name__)

# How long a question waits for a service that is still loading its index and model.
START_UP_SECONDS = 15 * 60


class ApiError(Exception):
    """A message that can be shown to the user."""


class StillStarting(ApiError):
    """The service is up but has not finished loading. Asking again later works."""


class SignedOut(ApiError):
    """The token is no longer accepted."""


def forwarding_headers(address: str | None, secret: str | None) -> dict[str, str]:
    """Tells the API which browser is asking. Without both, it sees only this server."""
    if not address or not secret:
        return {}
    return {"X-Client-Address": address, "X-Proxy-Secret": secret}


class Api:
    """Holds no token and no user data, so one instance is safe to share."""

    def __init__(self, http: httpx.Client) -> None:
        self.http = http

    def _call(self, method: str, path: str, token: str | None = None, **kwargs):
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        try:
            reply = self.http.request(method, path, headers=headers, **kwargs)
        except httpx.HTTPError as exc:
            log.warning("%s %s%s failed: %r", method, self.http.base_url, path, exc)
            raise ApiError("Cannot reach the service. Try again in a moment.") from exc
        if reply.status_code == 401 and token:
            raise SignedOut("Your session has ended. Sign in again.")
        if reply.status_code == 401:
            raise ApiError("Incorrect username or password.")
        if reply.status_code == 429:
            wait = reply.headers.get("Retry-After", "60")
            raise ApiError(f"Too many attempts. Try again in {wait} seconds.")
        if reply.status_code == 503 and "Retry-After" in reply.headers:
            raise StillStarting("The service is still starting. Try again in a few minutes.")
        if reply.status_code == 409:
            raise ApiError("That username is taken.")
        if reply.status_code == 422:
            raise ApiError(
                "The service did not accept that input. Check the length and characters."
            )
        if reply.status_code == 404 and method == "GET":
            return None
        if reply.status_code >= 400:
            reference = reply.headers.get("X-Request-ID", "none")
            raise ApiError(f"The service could not complete this. Reference: {reference}")
        return reply.json()

    def login(self, username: str, password: str) -> str:
        data = {"username": username, "password": password}
        return self._call("POST", "/auth/login", data=data)["access_token"]

    def register(self, username: str, password: str) -> None:
        self._call("POST", "/auth/register", json={"username": username, "password": password})

    def me(self, token: str) -> dict:
        return self._call("GET", "/me", token)

    def versions(self, token: str) -> list[dict]:
        return self._call("GET", "/versions", token) or []

    def query(self, token: str, **body) -> dict:
        deadline = time.monotonic() + START_UP_SECONDS
        while True:
            try:
                # A written answer from a local model can take a while.
                return self._call("POST", "/query", token, json=body, timeout=180.0)
            except StillStarting:
                if time.monotonic() >= deadline:
                    raise
            time.sleep(5)

    def result(self, token: str, name: str) -> dict | None:
        return self._call("GET", f"/results/{name}", token)
