from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("streamlit")

from streamlit.testing.v1 import AppTest

SCRIPT = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


class FakeApi:
    def __init__(self, passages=()):
        self.passages = list(passages)

    def login(self, username, password):
        return "tok"

    def me(self, token):
        return {"user_id": "u", "display_name": "alice", "groups": ["public"]}

    def versions(self, token):
        return [{"version": "v1", "current": True}]

    def query(self, token, **body):
        return {
            "arm": body["arm"],
            "k": body["k"],
            "version": "v1",
            "passages": self.passages,
            "answer": None,
            "notice": "",
        }

    def result(self, token, name):
        return None


def start(api):
    at = AppTest.from_file(SCRIPT, default_timeout=30)
    at.session_state["api"] = api
    return at.run()


def sign_in(at):
    at.text_input(key="username").input("alice")
    at.text_input(key="password").input("correct-horse-battery")
    at.button(key="FormSubmitter:sign_in-Sign in").click()
    return at.run()


def ask(at):
    at.text_area(key="question").input("exports")
    at.button(key="FormSubmitter:ask-Ask").click()
    return at.run()


def test_empty_state_does_not_mention_withholding():
    at = ask(sign_in(start(FakeApi())))
    assert not at.exception
    (info,) = [i.value for i in at.info]
    assert "documents you can read" in info
    assert not any(w in info.lower() for w in ("withheld", "hidden", "permission", "restricted"))


def test_passage_text_is_shown_as_plain_text():
    passage = {
        "n": 1,
        "chunk_id": "a#0",
        "doc_id": "a",
        "title": "<b>T</b>",
        "url": "javascript:alert(1)",
        "heading_path": ["H"],
        "text": "<script>x</script> ![](http://evil)",
    }
    at = ask(sign_in(start(FakeApi([passage]))))
    assert not at.exception
    assert passage["text"] in [t.value for t in at.text]
    assert not any("<script" in m.value or "javascript:" in m.value for m in at.markdown)


def test_results_empty_state_and_sign_out():
    at = sign_in(start(FakeApi()))
    at.sidebar.radio(key="page").set_value("Results").run()
    assert not at.exception and len(at.info) == 2
    at.sidebar.button(key="sign_out").click().run()
    assert "token" not in at.session_state
    assert at.text_input(key="username")
