"""Request and response bodies. What is not listed here cannot leave the server."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from .auth import MAX_PASSWORD_BYTES, MIN_PASSWORD_BYTES

Arm = Literal["bm25", "dense", "hybrid", "hybrid_score_weighted"]
MAX_QUESTION_CHARS = 1000


class Registration(BaseModel):
    username: str = Field(pattern=r"^[A-Za-z0-9._@+-]{3,64}$")
    password: str

    @field_validator("password")
    @classmethod
    def byte_length(cls, value: str) -> str:
        if not MIN_PASSWORD_BYTES <= len(value.encode("utf-8")) <= MAX_PASSWORD_BYTES:
            raise ValueError(
                f"password must be {MIN_PASSWORD_BYTES} to {MAX_PASSWORD_BYTES} bytes long"
            )
        return value


class Token(BaseModel):
    access_token: str
    token_type: str = "bearer"


class Me(BaseModel):
    user_id: str
    display_name: str
    groups: list[str]


class Query(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    k: int = Field(default=5, ge=1, le=10)
    arm: Arm = "hybrid_score_weighted"
    version: str | None = Field(default=None, pattern=r"^[A-Za-z0-9._-]{1,64}$")

    @field_validator("question")
    @classmethod
    def not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question is empty")
        return value.strip()


class Passage(BaseModel):
    """No score: lexical scores carry a trace of corpus statistics, forbidden text included."""

    n: int
    chunk_id: str
    doc_id: str
    title: str
    url: str
    heading_path: list[str]
    text: str


class QueryReply(BaseModel):
    arm: str
    k: int
    version: str
    passages: list[Passage]
    answer: str | None
    notice: str


class Version(BaseModel):
    """No chunk count: a corpus total includes documents the user may not read."""

    version: str
    built_at: str
    chunker: str
    embed_model: str
    current: bool
