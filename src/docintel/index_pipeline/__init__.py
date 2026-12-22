"""Turns documents into a versioned index. Never imports the query side."""

from .build import build_index, build_index_from_chunks, live_vectors, text_key

__all__ = ["build_index", "build_index_from_chunks", "live_vectors", "text_key"]
