"""Turns permitted passages into a reply: passages alone, or a written answer on top.

Passage text is untrusted. The vendored prompt numbers it and puts it under a PASSAGES
heading, which is a convention the model may ignore: a document can still steer the wording
of an answer. It cannot widen access, because the model sees only what this user may read
and has no tools.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from .._vendor.rag import generate as rag
from .._vendor.rag.chunking import Chunk
from .._vendor.rag.providers import LLMProvider, OllamaProvider
from ..config import Settings
from ..contracts import Hit

log = logging.getLogger(__name__)
# Its warnings quote the question; the audit log keeps only a hash.
logging.getLogger(rag.__name__).setLevel(logging.ERROR)


@dataclass(frozen=True)
class Reply:
    answer: str | None
    notice: str


Answerer = Callable[[str, Sequence[Hit]], Reply]

PASSAGES_NOTICE = "No written answer is produced on this server. Read the passages below."
BUSY_NOTICE = "The answer model is busy. The passages below are complete."
UNAVAILABLE_NOTICE = "The answer model is not available. The passages below are complete."
UNCHECKED_NOTICE = "The model's reply could not be checked, so it is not shown."
UNCITED_NOTICE = "This answer cites none of the passages. Check it against them."


def passages_only(question: str, hits: Sequence[Hit]) -> Reply:
    return Reply(None, PASSAGES_NOTICE)


def _prompt_prefix(hits: Sequence[Hit]) -> list[Hit]:
    """The leading hits that fit the context budget, so [n] in the answer is passage n."""
    used, kept = 0, []
    for hit in hits:
        used += min(len(hit.text), rag.MAX_PASSAGE_CHARS)
        if kept and used > rag.DEFAULT_CONTEXT_CHARS:
            break
        kept.append(hit)
    return kept


def llm_answerer(provider: LLMProvider) -> Answerer:
    def answer(question: str, hits: Sequence[Hit]) -> Reply:
        chunks = {
            h.chunk_id: Chunk(
                chunk_id=h.chunk_id,
                doc_id=h.doc_id,
                tool=h.doc_id.split("/")[0],
                title=h.title,
                url=h.url,
                heading_path=h.heading_path,
                text=h.text,
                start=0,
                end=len(h.text),
            )
            for h in _prompt_prefix(hits)
        }
        try:
            result = rag.generate(question, list(chunks), chunks, provider)
        except Exception as exc:  # any model fault must still return the passages
            log.warning("answer failed: %s", type(exc).__name__)
            return Reply(None, UNAVAILABLE_NOTICE)
        if result.refusal_reason == "provider_error":
            return Reply(None, UNAVAILABLE_NOTICE)
        if result.refused:
            if result.refusal_reason != "model":
                return Reply(None, UNCHECKED_NOTICE)
            # A refusing model can still write anything into the answer field.
            return Reply(rag.REFUSAL_TEXT, "")
        return Reply(result.clean_text, UNCITED_NOTICE if result.uncited else "")

    return answer


def build_answerer(settings: Settings) -> Answerer:
    if settings.answer_provider == "none":
        return passages_only
    if settings.answer_provider == "ollama":
        # The window must hold the whole prompt: Ollama cuts a long one from the start,
        # which is where the instructions are.
        return llm_answerer(
            OllamaProvider(model_name=settings.answer_model, timeout=120.0, num_ctx=8192)
        )
    raise ValueError(f"unknown answer_provider {settings.answer_provider!r}: use none or ollama")
