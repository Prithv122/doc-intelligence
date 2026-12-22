"""Extract from each document as recovered under one condition: one pass, one repair.

The prompts, schema, validation and outcome values are the vendored ones. Only the transport
differs, so the loop is restated here rather than called.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from pathlib import Path

from docintel._vendor.extract import schema as S
from docintel._vendor.extract.extract import (
    DEFAULT_PROMPT,
    NO_ANSWER,
    PROMPTS,
    REPAIR_PROMPT,
    Outcome,
    validate,
)
from docintel.acl.files import atomic_write
from docintel.contracts import CONDITIONS, Document

from .providers import ContextOverflow, ExtractionProvider, ProviderError


def extract_condition(
    documents: Sequence[Document],
    texts_by_doc: Mapping[str, str],
    provider: ExtractionProvider,
    condition: str,
    *,
    out_path: Path | None = None,
) -> list[dict]:
    """One row per document, in order, whatever happened.

    With `out_path`, rows are saved after every document and an answered row is reused while
    the condition, text, prompt, model and options are unchanged. Rows with no answer are
    tried again.
    """
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}")
    missing = [d.doc_id for d in documents if d.doc_id not in texts_by_doc]
    if missing:
        raise KeyError(f"no {condition} text for {missing}")

    saved: dict[tuple[str, str], dict] = {}
    if out_path is not None and out_path.exists():
        for line in out_path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            saved[row["condition"], row["doc_id"]] = row

    rows = []
    for document in documents:
        text = texts_by_doc[document.doc_id]
        key = (condition, document.doc_id)
        row = saved.get(key)
        if row is None or not _reusable(row, text, provider):
            row = _extract(document.doc_id, text, provider, condition)
            saved[key] = row
            if out_path is not None:
                lines = (json.dumps(r, ensure_ascii=False) + "\n" for r in saved.values())
                atomic_write(out_path, "".join(lines).encode())
        rows.append(row)
    return rows


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _digest(provider: ExtractionProvider) -> str:
    try:
        return provider.digest
    except ProviderError:
        return ""


def _reusable(row: dict, text: str, provider: ExtractionProvider) -> bool:
    if row["outcome"] in NO_ANSWER:
        return False
    if (row["text_sha256"], row["prompt"], row["model"], row.get("options")) != (
        _sha(text),
        DEFAULT_PROMPT,
        provider.model,
        provider.options,
    ):
        return False
    # With the server down the digest is unknown; finished rows still stand.
    return _digest(provider) in ("", row["digest"])


def _extract(doc_id: str, text: str, provider: ExtractionProvider, condition: str) -> dict:
    schema = S.json_schema()
    messages = [
        {"role": "system", "content": PROMPTS[DEFAULT_PROMPT]},
        {"role": "user", "content": text},
    ]
    replies = []
    errors: list[dict] = []
    extraction = None
    outcome = None
    failure = None
    repair_used = False
    try:
        replies.append(provider.complete(messages, schema))
        extraction, errors, _ = validate(replies[0].content, text)
        if extraction is not None:
            outcome = Outcome.VALID_FIRST_PASS
        else:
            repair_used = True
            raw = replies[0].content
            repair = REPAIR_PROMPT.format(
                raw=raw or "(the model returned nothing)",
                errors=json.dumps(errors, indent=1, ensure_ascii=False),
            )
            messages = [
                *messages,
                {"role": "assistant", "content": raw},
                {"role": "user", "content": repair},
            ]
            replies.append(provider.complete(messages, schema))
            extraction, errors, parseable = validate(replies[1].content, text)
            if extraction is not None:
                outcome = Outcome.VALID_AFTER_REPAIR
            elif replies[1].finish_reason == "length":
                outcome = Outcome.LENGTH_TRUNCATED
            elif not parseable:
                outcome = Outcome.UNPARSEABLE
            else:
                outcome = Outcome.INVALID_AFTER_REPAIR
    except ProviderError as exc:
        failure = str(exc)
        if isinstance(exc, ContextOverflow) and replies:
            # The first answer was too long to send back for repair. Asking again gives the
            # same answer, so this is the model's failure and is scored as one.
            truncated = replies[0].finish_reason == "length"
            outcome = Outcome.LENGTH_TRUNCATED if truncated else Outcome.INVALID_AFTER_REPAIR
        else:
            outcome = Outcome.PROVIDER_UNAVAILABLE if exc.unavailable else Outcome.PROVIDER_ERROR

    settings = [r.model_dump(mode="json") for r in extraction.settings] if extraction else []
    return {
        "doc_id": doc_id,
        "condition": condition,
        "prompt": DEFAULT_PROMPT,
        "model": provider.model,
        "options": provider.options,
        "digest": _digest(provider),
        "answering_model": replies[-1].model if replies else "",
        "outcome": outcome.value,
        "repair_used": repair_used,
        "finish_reason": replies[-1].finish_reason if replies else "",
        "first_finish_reason": replies[0].finish_reason if replies else "",
        "prompt_tokens": sum(r.prompt_tokens for r in replies),
        "completion_tokens": sum(r.completion_tokens for r in replies),
        "latency_s": round(sum(r.latency_s for r in replies), 3),
        "n_settings": len(settings),
        "settings": settings,
        "error": failure,
        "validation_errors": errors,
        "text_sha256": _sha(text),
    }
