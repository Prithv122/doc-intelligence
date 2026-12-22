import random

import pytest

from docintel._vendor.rag.chunking import chunk_heading
from docintel.contracts import Document, TextLine
from docintel.scan.assemble import assemble
from docintel.scan.chunks import chunk_scanned
from docintel.scan.errors import cer, edit_distance, wer


def line(text, y, x=100, page=0, start=-1, end=-1, height=26):
    return TextLine(text, page, (x, y, x + 10 * len(text), y + height), start, end)


def assert_offsets(scanned):
    assert len(scanned.line_offsets) == len(scanned.lines)
    for item, (a, b) in zip(scanned.lines, scanned.line_offsets, strict=True):
        assert scanned.text[a:b] == item.text


def test_paragraphs_from_geometry():
    lines = [
        line("# wraps onto", 100),
        line("the next line", 132),
        line("new paragraph", 188),
        line("cell", 220),
        line("other", 221, x=600),
        line("next page", 100, page=1),
    ]
    scanned = assemble("d", "textlayer", lines)
    assert scanned.text == "# wraps onto the next line\n\nnew paragraph cell other\n\nnext page"
    assert_offsets(scanned)


def test_wrapped_heading_stays_together():
    lines = [line("big heading", 100, height=42), line("goes on", 150, height=42)]
    lines += [line("body", 230), line("body", 262), line("body", 294)]
    assert assemble("d", "ocr_s0", lines).text.startswith("big heading goes on\n\nbody body")


@pytest.mark.parametrize("padding", [0, 5, 9])
def test_paragraphs_do_not_depend_on_how_tightly_the_detector_boxes_a_line(padding):
    tops = [100, 132, 164, 220, 276, 308, 364]
    lines = [line(f"line{i}", y - padding, height=26 + 2 * padding) for i, y in enumerate(tops)]
    text = assemble("d", "ocr_s3", lines).text
    assert text == "line0 line1 line2\n\nline3\n\nline4 line5\n\nline6"


def test_single_line_paragraphs_stay_apart():
    lines = [line(f"line{i}", 100 + 56 * i) for i in range(5)]
    assert assemble("d", "ocr_s0", lines).text.count("\n\n") == 4


def test_assemble_nothing():
    scanned = assemble("d", "ocr_s0", [])
    assert (scanned.text, scanned.line_offsets) == ("", ())


DOC = Document("d/x", "duckdb", "x.md", "X", "u", "## H\n\n" + "word " * 100 + "\n\n## I\n\ntail\n")


def test_markdown_chunks_keep_their_own_offsets():
    scanned = assemble(DOC.doc_id, "markdown", [])
    chunks, spans = chunk_scanned(scanned, DOC)
    assert chunks == chunk_heading(DOC)
    assert spans == {c.chunk_id: (c.start, c.end) for c in chunks}


def test_scanned_chunks_map_to_source_spans():
    lines = [
        line(f"line {i} " + "x" * 30, 100 + 32 * i, start=i * 50, end=i * 50 + 40) for i in range(6)
    ]
    lines.append(line("noise with no source " + "y" * 60, 400))
    scanned = assemble(DOC.doc_id, "ocr_s1", lines)
    chunks, spans = chunk_scanned(scanned, DOC, max_chars=100)
    assert [c.chunk_id for c in chunks] == [f"d/x#{n}" for n in range(len(chunks))]
    assert len(chunks) > 2 and set(spans) == {c.chunk_id for c in chunks}
    assert spans["d/x#0"][0] == 0
    assert max(end for _, end in spans.values()) == 290
    assert spans[chunks[-1].chunk_id] == (-1, -1)


@pytest.mark.parametrize(
    "first", ["# values.yaml key: 1", "#values.yaml key: 1", "```sql select 1"]
)
def test_recovered_text_is_never_parsed_as_markdown(first):
    lines = [line(first, 100, start=0, end=20), line("after", 188, start=30, end=35)]
    lines.append(line("```", 288, start=40, end=43))
    scanned = assemble(DOC.doc_id, "ocr_s0", lines)
    chunks, spans = chunk_scanned(scanned, DOC)
    assert [c.text for c in chunks] == [scanned.text]
    assert chunks[0].heading_path == ()
    assert spans["d/x#0"] == (0, 43)


def naive(a, b):
    previous = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        current = [i]
        for j, y in enumerate(b, 1):
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (x != y)))
        previous = current
    return previous[-1]


def test_edit_distance_matches_naive():
    rng = random.Random(1)
    for _ in range(300):
        a = "".join(rng.choice("ab c") for _ in range(rng.randrange(25)))
        b = "".join(rng.choice("ab c") for _ in range(rng.randrange(25)))
        assert edit_distance(a, b) == naive(a, b), (a, b)


def test_rates_are_micro_averaged_and_ignore_whitespace_shape():
    assert cer([("a  b\n\nc", "a b c")]) == 0
    assert cer([("abcd", "abcx"), ("ab", "ab")]) == pytest.approx(1 / 6)
    assert wer([("the cat sat", "the bat sat"), ("on", "on")]) == pytest.approx(1 / 4)
    assert cer([("", "")]) == 0
    assert cer([("", "a")]) == float("inf")


def test_a_line_that_starts_with_spaces_keeps_its_offsets():
    scanned = assemble(DOC.doc_id, "ocr_s0", [line("   " + "word " * 60, 100, start=0, end=300)])
    chunks, _ = chunk_scanned(scanned, DOC, max_chars=100)
    assert len(chunks) > 2
    assert all(scanned.text[c.start : c.end].strip() == c.text for c in chunks)
