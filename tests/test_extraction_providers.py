import io
import json
import urllib.error

import pytest

from docintel.extraction import providers as P
from test_extraction_fakes import Scripted

MESSAGES = [{"role": "user", "content": "hello"}]
SCHEMA = {"type": "object"}


def serve(monkeypatch, chat=None, tags=None, error=None):
    sent = []

    def fake_open(request, timeout):
        if error is not None:
            raise error
        sent.append((request.full_url, json.loads(request.data) if request.data else None))
        body = chat if request.full_url.endswith("/api/chat") else tags
        return io.BytesIO(json.dumps(body).encode("utf-8"))

    monkeypatch.setattr(P._OPENER, "open", fake_open)
    return sent


CHAT = {
    "model": "m:latest",
    "message": {"content": "{}"},
    "done_reason": "stop",
    "prompt_eval_count": 7,
    "eval_count": 2,
}


def test_ollama_request_and_reply(monkeypatch):
    sent = serve(monkeypatch, chat=CHAT)
    reply = P.OllamaProvider("m").complete(MESSAGES, SCHEMA)
    url, body = sent[0]
    assert url == "http://127.0.0.1:11434/api/chat"
    assert body["format"] == SCHEMA
    assert body["options"]["temperature"] == 0
    assert body["options"]["seed"] == 48
    assert body["options"]["num_ctx"] == 32768
    assert body["truncate"] is False and body["stream"] is False
    assert (reply.content, reply.finish_reason, reply.prompt_tokens) == ("{}", "stop", 7)


def test_digest_comes_from_the_tag_list(monkeypatch):
    serve(monkeypatch, tags={"models": [{"name": "m:latest", "digest": "abc"}]})
    assert P.OllamaProvider("m").digest == "abc"
    with pytest.raises(P.ProviderError) as caught:
        P.OllamaProvider("other").digest  # noqa: B018
    assert caught.value.unavailable


def test_input_that_does_not_fit_is_refused_before_sending(monkeypatch):
    sent = serve(monkeypatch, chat=CHAT)
    provider = P.OllamaProvider("m", num_ctx=1000, num_predict=500)
    with pytest.raises(P.ContextOverflow):
        provider.complete([{"role": "user", "content": "x" * 3000}], SCHEMA)
    assert sent == []


@pytest.mark.parametrize(
    ("error", "unavailable"),
    [
        (urllib.error.URLError("refused"), True),
        (urllib.error.HTTPError("u", 404, "no model", {}, io.BytesIO(b"no")), True),
        (urllib.error.HTTPError("u", 500, "boom", {}, io.BytesIO(b"no")), False),
        (TimeoutError("slow"), False),
    ],
)
def test_transport_failures_become_provider_errors(monkeypatch, error, unavailable):
    serve(monkeypatch, error=error)
    with pytest.raises(P.ProviderError) as caught:
        P.OllamaProvider("m").complete(MESSAGES, SCHEMA)
    assert caught.value.unavailable is unavailable


def test_cache_replays_without_the_model(tmp_path):
    live = P.CachedProvider(Scripted("one"), tmp_path)
    assert live.complete(MESSAGES, SCHEMA).content == "one"
    assert live.complete(MESSAGES, SCHEMA).content == "one"

    offline = Scripted()
    offline.digest = None
    replay = P.CachedProvider(offline, tmp_path, replay_only=True)
    assert replay.digest == "d1"
    assert replay.complete(MESSAGES, SCHEMA).content == "one"
    assert offline.calls == []
    assert not list(tmp_path.glob("*.tmp"))


@pytest.mark.parametrize("change", ["messages", "schema", "options", "digest"])
def test_any_change_to_the_request_misses(tmp_path, change):
    P.CachedProvider(Scripted("one"), tmp_path).complete(MESSAGES, SCHEMA)
    inner = Scripted("two")
    messages, schema = MESSAGES, SCHEMA
    if change == "messages":
        messages = [{"role": "user", "content": "other"}]
    elif change == "schema":
        schema = {"type": "array"}
    elif change == "options":
        inner.options = {"temperature": 1}
    else:
        inner.digest = "d2"
    assert P.CachedProvider(inner, tmp_path).complete(messages, schema).content == "two"


def test_replay_miss_raises(tmp_path):
    replay = P.CachedProvider(Scripted(), tmp_path, replay_only=True)
    with pytest.raises(P.CacheMiss):
        replay.complete(MESSAGES, SCHEMA)
    P.CachedProvider(Scripted("one"), tmp_path).complete(MESSAGES, SCHEMA)
    with pytest.raises(P.CacheMiss):
        replay.complete([{"role": "user", "content": "new"}], SCHEMA)
