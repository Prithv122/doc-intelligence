"""A model-free embedder for tests and the offline demo."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence

import numpy as np

from docintel._vendor.rag.bm25 import tokenize
from docintel._vendor.rag.dense import l2_normalise


class HashEmbedder:
    """Signed bag of hashed tokens. Same text, same vector, on every machine.

    It only measures shared words, so it says nothing about how good a real model is.
    """

    def __init__(self, dim: int = 64) -> None:
        self._dim = dim

    @property
    def name(self) -> str:
        return f"hash-{self._dim}"

    @property
    def dim(self) -> int:
        return self._dim

    def encode_documents(self, texts: Sequence[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self._dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in tokenize(text):
                digest = hashlib.sha256(token.encode()).digest()
                slot = int.from_bytes(digest[:4], "big") % self._dim
                vectors[row, slot] += 1.0 if digest[4] & 1 else -1.0
        return l2_normalise(vectors)

    def encode_query(self, text: str) -> np.ndarray:
        return self.encode_documents([text])[0]
