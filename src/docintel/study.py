"""The scan study: swap 79 documents for their recovered text, rebuild, and score.

This is the only module that joins scanning, indexing and scoring. Everything it decides
(which documents, which questions, which condition differs in what) is EVAL_PLAN §2 and §3.
"""

from __future__ import annotations

import gzip
import json
import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from docintel._vendor.rag.chunking import Chunk, chunk_heading
from docintel._vendor.rag.dense import l2_normalise
from docintel._vendor.rag.groundtruth import Question, load_questions
from docintel.contracts import ChunkACL, Document, Principal, ScannedDocument, TextLine
from docintel.evalx.retrieval import ChunkSpan
from docintel.index_pipeline.build import text_key
from docintel.scan.chunks import chunk_scanned

CORPUS = Path("data/corpus/docs.jsonl.gz")
QUESTIONS = Path("data/questions.jsonl")
MAX_CHARS = 16_000
DEV_EVIDENCE_DOC = "duckdb/sql/statements/export"
DEV_EXTRA = 9
SEED = 48
ARMS = ("bm25", "dense", "hybrid_score_weighted")

#: The study measures retrieval, not permissions, so one reader may see every chunk.
READER = Principal("study", frozenset({"study"}))


def load_corpus(path: Path = CORPUS) -> list[Document]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [Document.from_dict(json.loads(line)) for line in handle if line.strip()]


@dataclass(frozen=True)
class Split:
    scan_docs: tuple[str, ...]
    dev_docs: tuple[str, ...]
    questions: tuple[Question, ...]


def make_split(documents: Sequence[Document], questions: Iterable[Question]) -> Split:
    """The test documents and questions, and the development pages kept apart from them."""
    questions = list(questions)
    size = {d.doc_id: len(d.text) for d in documents}
    evidence = {e.doc_id for q in questions for e in q.evidence}
    scan = {d for d in evidence if size[d] <= MAX_CHARS} - {DEV_EVIDENCE_DOC}
    test = tuple(q for q in questions if q.evidence and {e.doc_id for e in q.evidence} <= scan)
    # Development documents come from outside the evidence, so nothing tuned on them can
    # have seen a test page.
    pool = sorted(d for d, n in size.items() if 1_500 <= n <= MAX_CHARS and d not in evidence)
    dev = (DEV_EVIDENCE_DOC, *random.Random(SEED).sample(pool, DEV_EXTRA))
    return Split(tuple(sorted(scan)), dev, test)


def load_split() -> tuple[list[Document], Split]:
    documents = load_corpus()
    return documents, make_split(documents, load_questions(QUESTIONS))


def condition_chunks(
    documents: Sequence[Document], scans: Mapping[str, ScannedDocument]
) -> tuple[list[Chunk], list[ChunkSpan]]:
    """Chunks of the whole corpus with the scanned documents swapped in, and their spans.

    A scanned chunk gets one span per recognised line, so text between two matched lines that
    was never recovered does not count as covered.
    """
    chunks: list[Chunk] = []
    spans: list[ChunkSpan] = []
    for document in documents:
        scanned = scans.get(document.doc_id)
        if scanned is None or scanned.condition == "markdown":
            made = chunk_heading(document)
            spans += [ChunkSpan(c.chunk_id, c.doc_id, c.start, c.end) for c in made]
        else:
            made, _ = chunk_scanned(scanned, document)
            for c in made:
                spans += [
                    ChunkSpan(c.chunk_id, c.doc_id, line.source_start, line.source_end)
                    for line, (start, end) in zip(scanned.lines, scanned.line_offsets, strict=True)
                    if start < c.end and end > c.start and line.source_start >= 0
                ]
        chunks += made
    return chunks, spans


def study_acls(chunks: Iterable[Chunk]) -> dict[str, ChunkACL]:
    return {c.chunk_id: ChunkACL(c.chunk_id, READER.groups) for c in chunks}


def reuse_vectors(index_dir: Path) -> dict[str, np.ndarray]:
    """Vectors of a production-rag index, keyed by the exact text that was embedded.

    Only an unprefixed strategy (`heading`) can be reused: its embedded text is the chunk text.
    """
    with (index_dir / "chunks.jsonl").open(encoding="utf-8") as handle:
        texts = {(row := json.loads(line))["chunk_id"]: row["text"] for line in handle}
    ids = json.loads((index_dir / "dense" / "meta.json").read_text(encoding="utf-8"))["chunk_ids"]
    vectors = l2_normalise(np.load(index_dir / "dense" / "vectors.npy"))
    return {text_key(texts[cid]): vectors[row] for row, cid in enumerate(ids)}


# -- recovered text, stored so scoring can be repeated without the OCR engine -----------
def save_scans(path: Path, scans: Iterable[ScannedDocument]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as raw, gzip.GzipFile("", "wb", 9, raw, mtime=0) as packed:
        for scan in sorted(scans, key=lambda s: (s.doc_id, s.condition)):
            packed.write((json.dumps(asdict(scan), ensure_ascii=False) + "\n").encode("utf-8"))


def load_scans(path: Path) -> list[ScannedDocument]:
    out = []
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            lines = tuple(TextLine(**{**t, "box": tuple(t["box"])}) for t in row["lines"])
            offsets = tuple((a, b) for a, b in row["line_offsets"])
            out.append(
                ScannedDocument(row["doc_id"], row["condition"], lines, row["text"], offsets)
            )
    return out
