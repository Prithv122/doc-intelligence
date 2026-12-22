"""Append-only record of who was shown what. One JSON object per line."""

from __future__ import annotations

import hashlib
import json
import threading
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path


class AuditLog:
    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def record(
        self,
        *,
        request_id: str,
        user_id: str,
        question: str,
        version: str,
        arm: str,
        chunk_ids: Sequence[str],
    ) -> None:
        """Raises if the line cannot be written, so nothing is returned unrecorded."""
        line = json.dumps(
            {
                "time": datetime.now(UTC).isoformat(),
                "request_id": request_id,
                "user_id": user_id,
                # A hash lets a known question be traced without keeping what people ask.
                "question_sha256": hashlib.sha256(
                    question.encode("utf-8", "surrogatepass")
                ).hexdigest(),
                "version": version,
                "arm": arm,
                "chunk_ids": list(chunk_ids),
            }
        )
        with self._lock, self.path.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(line + "\n")
