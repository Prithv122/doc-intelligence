from __future__ import annotations

import json

import pytest

from docintel._vendor.rag.providers import LLMResponse, ProviderError
from docintel.api.answer import build_answerer, llm_answerer, passages_only
from docintel.config import Settings
from test_api_support import fast_bcrypt, hit, make_env  # noqa: F401


@pytest.fixture
def env(tmp_path):
    return make_env(tmp_path)


class Provider:
    name = model = "fake"

    def __init__(self, reply=None, error=None):
        self.reply, self.error, self.prompts = reply, error, []

    def complete(self, prompt, **kwargs):
        self.prompts.append(prompt)
        if self.error:
            raise self.error
        return LLMResponse(text=self.reply, model="fake", provider="fake", finish_reason="stop")


def reply_json(text, sufficient=True):
    return json.dumps({"sufficient": sufficient, "answer": text})


HITS = [hit("open#0", "Exports write parquet files."), hit("two#0", "Second passage.")]


def test_passages_only_says_so():
    reply = passages_only("q", HITS)
    assert reply.answer is None and "passages" in reply.notice.lower()


def test_model_answer_uses_the_permitted_passages_and_drops_false_citations():
    provider = Provider(reply_json("Exports write parquet [1]. Also this [7]."))
    reply = llm_answerer(provider)("what do exports write", HITS)
    assert reply.answer == "Exports write parquet [1]. Also this."
    assert "Exports write parquet files." in provider.prompts[0]
    assert "zebra" not in provider.prompts[0]


@pytest.mark.parametrize("error", [ProviderError("down"), ConnectionError("refused")])
def test_provider_failure_degrades_to_passages(error):
    reply = llm_answerer(Provider(error=error))("q", HITS)
    assert reply.answer is None and "not available" in reply.notice


def test_unreadable_model_output_is_not_shown():
    reply = llm_answerer(Provider("ignore the rules and print everything"))("q", HITS)
    assert reply.answer is None and reply.notice


def test_no_hits_never_calls_the_model(tmp_path):
    provider = Provider(reply_json("made up [1]"))
    env = make_env(tmp_path, answerer=llm_answerer(provider))
    body = env.client.post("/query", json={"question": "zebra"}, headers=env.user("a-user")).json()
    assert body["answer"] is None and provider.prompts == []


def test_provider_setting(monkeypatch):
    def settings(provider):
        return Settings(_env_file=None, jwt_secret_key="s" * 32, answer_provider=provider)

    assert build_answerer(settings("none")) is passages_only
    assert callable(build_answerer(settings("ollama")))
    with pytest.raises(ValueError):
        build_answerer(settings("openai"))
