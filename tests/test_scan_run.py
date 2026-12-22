import json

import pytest

from docintel.contracts import Document
from docintel.scan.chunks import chunk_scanned
from docintel.scan.errors import cer
from docintel.scan.reader import FakeReader
from docintel.scan.run import scan_corpus, scan_document


def doc(doc_id="d/x", text=None):
    text = text or "# Title\n\n" + "\n\n".join(
        f"Paragraph {i} about exporting a table." for i in range(8)
    )
    return Document(doc_id, "duckdb", "x.md", "X", "u", text)


def clean_reader():
    return FakeReader(char_error_rate=0, drop_rate=0, split_rate=0)


def test_markdown_passes_through(tmp_path):
    scanned = scan_document(doc(), "markdown", clean_reader(), tmp_path)
    assert scanned.text == doc().text and scanned.lines == ()


def test_perfect_reader_matches_the_textlayer(tmp_path):
    reader = clean_reader()
    truth = scan_document(doc(), "textlayer", reader, tmp_path)
    assert reader.calls == 0 and "#" not in truth.text
    for condition in ("ocr_s0", "ocr_s3"):
        read = scan_document(doc(), condition, reader, tmp_path)
        assert read.text == truth.text
        assert [(x.source_start, x.source_end) for x in read.lines] == [
            (x.source_start, x.source_end) for x in truth.lines
        ]


def test_noisy_reader_is_seeded_and_keeps_spans(tmp_path):
    noisy = FakeReader(seed=3, char_error_rate=0.05, drop_rate=0.1, split_rate=0.5)
    truth = scan_document(doc(), "textlayer", noisy, tmp_path)
    first = scan_document(doc(), "ocr_s2", noisy, tmp_path / "a")
    assert first == scan_document(doc(), "ocr_s2", noisy, tmp_path / "b")
    assert 0 < cer([(truth.text, first.text)]) < 0.5
    assert all(x.source_start >= 0 for x in first.lines)
    chunks, spans = chunk_scanned(first, doc())
    assert chunks and spans[chunks[0].chunk_id][0] >= 0


def test_cache_resumes_without_reading_again(tmp_path):
    reader = clean_reader()
    first = scan_document(doc(), "ocr_s1", reader, tmp_path)
    calls = reader.calls
    assert calls > 0
    assert scan_document(doc(), "ocr_s1", reader, tmp_path) == first
    assert reader.calls == calls
    assert not list(tmp_path.rglob("*.tmp"))
    changed = doc(text="Different text.")
    assert scan_document(changed, "ocr_s1", reader, tmp_path).text == "Different text."


def test_broken_cache_file_is_read_again(tmp_path):
    reader = clean_reader()
    first = scan_document(doc(), "ocr_s0", reader, tmp_path)
    for path in tmp_path.rglob("*.json"):
        path.write_text(json.dumps({"lines": 1})[:5], encoding="utf-8")
    assert scan_document(doc(), "ocr_s0", reader, tmp_path) == first


class Flaky(FakeReader):
    def read(self, image):
        if self.calls == 0:
            self.calls += 1
            raise RuntimeError("engine fell over")
        return super().read(image)


def test_corpus_records_a_bad_page_and_keeps_every_document(tmp_path):
    reader = Flaky(char_error_rate=0, drop_rate=0, split_rate=0)
    documents = [doc("d/a"), doc("d/b"), doc("d/empty", "<!-- -->")]
    seen = []
    result = scan_corpus(
        documents, ["textlayer", "ocr_s0"], reader, tmp_path, lambda *a: seen.append(a)
    )
    assert set(result.scans) == {(d.doc_id, c) for d in documents for c in ("textlayer", "ocr_s0")}
    (failure,) = result.failures
    assert (failure.doc_id, failure.condition, failure.page) == ("d/a", "ocr_s0", 0)
    assert "engine fell over" in failure.error
    assert result.scans["d/b", "ocr_s0"].text
    assert seen[-1][:2] == (6, 6)


def test_single_document_does_not_hide_a_bad_page(tmp_path):
    with pytest.raises(RuntimeError, match="engine fell over"):
        scan_document(doc(), "ocr_s0", Flaky(), tmp_path)


def test_unknown_condition(tmp_path):
    with pytest.raises(ValueError, match="ocr_s9"):
        scan_document(doc(), "ocr_s9", clean_reader(), tmp_path)


def test_paddle_is_not_imported_until_a_page_is_read():
    import sys

    from docintel.scan.reader import PaddleReader

    assert PaddleReader().name.startswith("paddle:PP-OCRv5_mobile_det")
    assert "paddleocr" not in sys.modules
