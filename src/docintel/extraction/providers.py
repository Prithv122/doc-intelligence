"""Where completions come from: a local Ollama model, with a replayable disk cache."""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import tempfile
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

from docintel._vendor.extract.extract import MAX_OUTPUT_TOKENS

OLLAMA_URL = "http://127.0.0.1:11434"
SEED = 48
NUM_CTX = 32768
"""The longest section is about 4,500 characters. The rest of the window is for the repair
turn, which carries the first answer twice plus the validation errors."""
CHARS_PER_TOKEN = 3
"""Deliberately low, so the token estimate errs high. There is no tokenizer to ask."""

# A local server must not be reached through whatever proxy the environment names.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class ProviderError(RuntimeError):
    """No answer was produced. `unavailable` means no retry can help until something is fixed."""

    def __init__(self, message: str, *, unavailable: bool = False):
        super().__init__(message)
        self.unavailable = unavailable


class ContextOverflow(ProviderError):
    """The request would not fit the context window, so it was not sent."""


class CacheMiss(RuntimeError):
    """Replay-only and the request is not cached. Never turned into a result row."""


@dataclass(frozen=True)
class ProviderReply:
    content: str
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    model: str


class ExtractionProvider(Protocol):
    """`model`, `digest` and `options` identify what would answer; they key the cache."""

    model: str

    @property
    def digest(self) -> str: ...

    @property
    def options(self) -> dict: ...

    def complete(self, messages: list[dict], schema: dict) -> ProviderReply: ...


class OllamaProvider:
    def __init__(
        self,
        model: str,
        *,
        base_url: str = OLLAMA_URL,
        num_ctx: int = NUM_CTX,
        num_predict: int = MAX_OUTPUT_TOKENS,
        timeout: float = 1800.0,
    ):
        self.model = model
        self._base_url = base_url
        self._timeout = timeout
        self._options = {
            "temperature": 0,
            "seed": SEED,
            "num_ctx": num_ctx,
            "num_predict": num_predict,
        }
        self._digest: str | None = None

    @property
    def options(self) -> dict:
        return dict(self._options)

    @property
    def digest(self) -> str:
        if self._digest is None:
            wanted = {self.model, f"{self.model}:latest"}
            for entry in self._send("/api/tags").get("models", []):
                if entry.get("name") in wanted:
                    self._digest = entry["digest"]
                    break
            else:
                raise ProviderError(f"model {self.model!r} is not pulled", unavailable=True)
        return self._digest

    def complete(self, messages: list[dict], schema: dict) -> ProviderReply:
        # Ollama drops the start of an over-long prompt without saying so, which here would
        # be the instructions. Refuse first; `truncate` and `shift` are the second guard.
        chars = sum(len(m["content"]) for m in messages) + len(json.dumps(schema))
        needed = chars // CHARS_PER_TOKEN + 1 + self._options["num_predict"]
        if needed > self._options["num_ctx"]:
            limit = self._options["num_ctx"]
            raise ContextOverflow(
                f"needs about {needed} tokens with the answer, num_ctx is {limit}"
            )
        body = self._send(
            "/api/chat",
            {
                "model": self.model,
                "messages": messages,
                "format": schema,
                "options": self.options,
                "stream": False,
                "truncate": False,
                "shift": False,
            },
        )
        if "message" not in body:
            raise ProviderError(f"no message in reply: {body.get('error', body)}")
        return ProviderReply(
            content=body["message"].get("content") or "",
            finish_reason=body.get("done_reason") or "",
            prompt_tokens=int(body.get("prompt_eval_count") or 0),
            completion_tokens=int(body.get("eval_count") or 0),
            latency_s=round((body.get("total_duration") or 0) / 1e9, 3),
            model=body.get("model") or self.model,
        )

    def _send(self, path: str, payload: dict | None = None) -> dict:
        request = urllib.request.Request(
            self._base_url + path,
            data=None if payload is None else json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with _OPENER.open(request, timeout=self._timeout) as response:
                return json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            raise ProviderError(f"HTTP {exc.code}: {detail}", unavailable=exc.code == 404) from exc
        except TimeoutError as exc:
            raise ProviderError(f"timed out: {exc}") from exc
        except (urllib.error.URLError, ConnectionError) as exc:
            raise ProviderError(f"cannot reach {self._base_url}: {exc}", unavailable=True) from exc
        except (http.client.HTTPException, ValueError) as exc:
            raise ProviderError(f"broken reply: {type(exc).__name__}: {exc}") from exc


def atomic_write(path: Path, text: str) -> None:
    """Replace `path` in one step, so a killed run never leaves half a file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as file:
        file.write(text)
    os.replace(temp, path)


class CachedProvider:
    """Caches successful replies. With `replay_only` the model is never contacted.

    Digests seen on live runs are kept in `models.json`, so a replay can rebuild the cache
    key on a machine with no model installed.
    """

    def __init__(self, inner: ExtractionProvider, cache_dir: Path, *, replay_only: bool = False):
        self._inner = inner
        self._dir = Path(cache_dir)
        self._replay_only = replay_only
        self.model = inner.model
        self._digest: str | None = None

    @property
    def options(self) -> dict:
        return self._inner.options

    @property
    def digest(self) -> str:
        if self._digest is None:
            index = self._dir / "models.json"
            known = json.loads(index.read_text(encoding="utf-8")) if index.exists() else {}
            if self._replay_only:
                if self.model not in known:
                    raise CacheMiss(f"nothing cached for model {self.model!r} in {self._dir}")
                self._digest = known[self.model]
            else:
                self._digest = self._inner.digest
                if known.get(self.model) != self._digest:
                    known[self.model] = self._digest
                    atomic_write(index, json.dumps(known, indent=1, sort_keys=True) + "\n")
        return self._digest

    def complete(self, messages: list[dict], schema: dict) -> ProviderReply:
        request = {
            "model": self.model,
            "digest": self.digest,
            "messages": messages,
            "schema": schema,
            "options": self.options,
        }
        blob = json.dumps(request, sort_keys=True, ensure_ascii=False)
        path = self._dir / f"{hashlib.sha256(blob.encode('utf-8')).hexdigest()}.json"
        if path.exists():
            return ProviderReply(**json.loads(path.read_text(encoding="utf-8")))
        if self._replay_only:
            raise CacheMiss(f"request is not cached: {path.name}")
        reply = self._inner.complete(messages, schema)
        atomic_write(path, json.dumps(asdict(reply), ensure_ascii=False, indent=1) + "\n")
        return reply
