"""Start the Docker image on an index and time the first question.

    docker build -t doc-intelligence .
    python scripts/image_check.py                  # a small index, no model download
    python scripts/image_check.py --index index    # the real one, started twice

Standard library only. Removes the containers, volumes and accounts it creates.
"""

from __future__ import annotations

import argparse
import json
import secrets
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = f"docintel-check-{secrets.token_hex(3)}"


def docker(*args: str, check: bool = True) -> str:
    done = subprocess.run(["docker", *args], capture_output=True, text=True, encoding="utf-8")
    if check and done.returncode:
        raise SystemExit(f"docker {args[0]} failed:\n{done.stdout[-2000:]}{done.stderr[-2000:]}")
    return done.stdout.strip()


def call(url: str, data: bytes | None = None, **headers: str) -> dict:
    request = urllib.request.Request(url, data, headers)
    with urllib.request.urlopen(request, timeout=180) as reply:
        return json.load(reply)


def wait_until_ready(base: str, minutes: int) -> float:
    start = time.monotonic()
    while time.monotonic() - start < minutes * 60:
        try:
            call(f"{base}/readyz")
            return time.monotonic() - start
        except (OSError, urllib.error.URLError):
            time.sleep(1)
    raise SystemExit(f"not ready after {minutes} minutes:\n{docker('logs', NAME)[-3000:]}")


def first_question(base: str, password: str) -> tuple[float, int]:
    form = urllib.parse.urlencode({"username": "ada", "password": password}).encode()
    token = call(f"{base}/auth/login", form)["access_token"]
    body = json.dumps({"question": "How do I read a CSV file?"}).encode()
    start = time.monotonic()
    reply = call(
        f"{base}/query",
        body,
        **{"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    )
    return time.monotonic() - start, len(reply["passages"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--image", default="doc-intelligence")
    parser.add_argument("--index", type=Path, help="an index to serve; default builds a small one")
    parser.add_argument("--minutes", type=int, default=15, help="how long a start may take")
    args = parser.parse_args()

    # The small index needs no model, so check separately that its library is there and loads.
    docker("run", "--rm", args.image, "python", "-c", "import sentence_transformers")
    password = secrets.token_urlsafe(18)
    index = str(args.index.resolve()) if args.index else NAME  # a folder, or a new volume
    try:
        if not args.index:
            corpus = f"{ROOT / 'data' / 'corpus'}:/app/data/corpus:ro"
            build = ["docintel", "index", "build", "--embedder", "hash"]
            # As root, because a new volume belongs to root. The service only reads it.
            mounts = ["-v", f"{NAME}:/app/index", "-v", corpus]
            docker("run", "--rm", "--user", "root", *mounts, args.image, *build)
        docker(
            *("run", "-d", "--name", NAME, "-p", "127.0.0.1::8000"),
            *("-e", f"DOCINTEL_JWT_SECRET_KEY={secrets.token_urlsafe(48)}"),
            *("-e", "DOCINTEL_ANSWER_PROVIDER=none"),
            *("-e", "DOCINTEL_USERS_PATH=/app/data/accounts/users.json"),
            *("-v", f"{index}:/app/index:ro", args.image),
        )
        seed = ["docintel", "users", "seed", "--users", "data/accounts/users.json"]
        docker("exec", "-e", f"DOCINTEL_DEMO_PASSWORD={password}", NAME, *seed)
        for start in ("first start", "restart") if args.index else ("first start",):
            if start == "restart":
                docker("restart", NAME)
            base = "http://" + docker("port", NAME, "8000").splitlines()[0]
            ready = wait_until_ready(base, args.minutes)
            took, passages = first_question(base, password)
            print(
                f"{start}: ready after {ready:.0f} s, first question {took:.1f} s, "
                f"{passages} passages",
                flush=True,
            )
            if not passages:
                print("the first question found nothing", file=sys.stderr)
                return 1
    finally:
        docker("rm", "-f", "-v", NAME, check=False)
        docker("volume", "rm", NAME, check=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
