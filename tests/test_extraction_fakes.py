"""Scripted stand-ins shared by the extraction tests. No model, no network."""

from __future__ import annotations

import json

from docintel.contracts import Document
from docintel.extraction.providers import ProviderReply


def document(doc_id: str, text: str) -> Document:
    return Document(
        doc_id=doc_id, tool="duckdb", path=f"{doc_id}.md", title=doc_id, url="", text=text
    )


def record(name: str, evidence: str) -> dict:
    return {
        "name": name,
        "input_type": "VARCHAR",
        "scope": "GLOBAL",
        "evidence": evidence,
        "default_kind": "absent",
        "default_value": None,
        "default_evidence": None,
    }


def answer(*records: dict) -> str:
    return json.dumps({"settings": list(records)})


class Scripted:
    """Returns the scripted replies in order. An exception in the script is raised."""

    model = "fake:1"
    digest = "d1"

    def __init__(self, *script):
        self.options = {"temperature": 0}
        self.script = list(script)
        self.calls: list[list[dict]] = []

    def complete(self, messages, schema) -> ProviderReply:
        self.calls.append(messages)
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        content, finish = item if isinstance(item, tuple) else (item, "stop")
        return ProviderReply(content, finish, 10, 5, 0.5, self.model)
