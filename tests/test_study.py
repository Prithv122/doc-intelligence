from __future__ import annotations

import pytest

from docintel import study
from docintel._vendor.rag.groundtruth import Evidence, Question
from docintel.contracts import Document, ScannedDocument, TextLine
from docintel.evalx.retrieval import gold_for


@pytest.fixture(scope="module")
def split():
    return study.load_split()


def test_split_matches_the_evaluation_plan(split):
    documents, s = split
    assert (len(documents), len(s.scan_docs), len(s.questions)) == (2155, 79, 134)
    assert sum(q.verified == "accepted" for q in s.questions) == 44
    assert len(set(s.dev_docs)) == 10


def test_development_pages_never_touch_the_test_set(split):
    _, s = split
    assert not set(s.dev_docs) & set(s.scan_docs)
    assert not set(s.dev_docs) & {e.doc_id for q in s.questions for e in q.evidence}


def test_every_question_quote_is_where_its_span_says(split):
    documents, s = split
    text = {d.doc_id: d.text for d in documents}
    for q in s.questions:
        for e in q.evidence:
            assert text[e.doc_id][e.start : e.end] == e.quote


def _doc(doc_id: str, text: str) -> Document:
    return Document(doc_id, "duckdb", "", doc_id, "https://example.org", text)


def test_only_the_scanned_document_changes_and_garbled_text_keeps_its_gold():
    a, b = _doc("a", "Alpha one.\n\nBeta two."), _doc("b", "Gamma three.")
    lines = (
        TextLine("A1pha 0ne.", 0, (0, 0, 9, 9), 0, 10),
        TextLine("Bcta tvvo.", 0, (0, 30, 9, 39), 12, 21),
    )
    scan = ScannedDocument("a", "ocr_s2", lines, "A1pha 0ne.\n\nBcta tvvo.", ((0, 10), (12, 22)))
    chunks, spans = study.condition_chunks([a, b], {"a": scan})
    texts = {c.chunk_id: c.text for c in chunks}
    assert "A1pha" in texts["a#0"] and texts["b#0"] == "Gamma three."
    question = Question("q", "?", "", (Evidence("a", 12, 21, "Beta two."),))
    assert gold_for(question, spans) == {"a#0"}


def test_a_line_that_was_never_read_is_not_covered():
    a = _doc("a", "Alpha one.\n\nBeta two.\n\nGamma three.")
    lines = (
        TextLine("Alpha one.", 0, (0, 0, 9, 9), 0, 10),
        TextLine("Gamma three.", 0, (0, 60, 9, 69), 23, 35),
    )
    scan = ScannedDocument("a", "ocr_s2", lines, "Alpha one.\n\nGamma three.", ((0, 10), (12, 24)))
    _, spans = study.condition_chunks([a], {"a": scan})
    assert gold_for(Question("q", "?", "", (Evidence("a", 12, 21, "Beta two."),)), spans) == set()


def test_scans_survive_a_round_trip_and_the_file_is_reproducible(tmp_path):
    line = TextLine("x é y", 0, (0.0, 1.0, 2.0, 3.0), 4, 9, 0.5)
    scan = ScannedDocument("a", "ocr_s0", (line,), "x é y", ((0, 5),))
    study.save_scans(tmp_path / "one.gz", [scan])
    study.save_scans(tmp_path / "two.gz", [scan])
    assert study.load_scans(tmp_path / "one.gz") == [scan]
    assert (tmp_path / "one.gz").read_bytes() == (tmp_path / "two.gz").read_bytes()
