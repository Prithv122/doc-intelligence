import re

import numpy as np
import pytest

from docintel.contracts import Document
from docintel.scan.render import MARGIN, PAGE_HEIGHT, PAGE_WIDTH, render


def doc(text: str) -> Document:
    return Document("d/x", "duckdb", "x.md", "X", "u", text)


def is_subsequence(needle: str, haystack: str) -> bool:
    it = iter(haystack)
    return all(c in it for c in needle)


def check_invariants(text: str, pages) -> None:
    previous = (0, 0)
    for line in pages.lines:
        assert line.text.strip() == line.text and line.text
        assert 0 <= line.source_start < line.source_end <= len(text)
        source = "".join(text[line.source_start : line.source_end].split())
        assert is_subsequence("".join(line.text.split()), source), line.text
        assert line.source_start >= previous[0] and line.source_end >= previous[1]
        previous = (line.source_start, line.source_end)
        x0, y0, x1, y1 = line.box
        assert MARGIN <= x0 < x1 <= PAGE_WIDTH - MARGIN + 1
        assert MARGIN <= y0 < y1 <= PAGE_HEIGHT - MARGIN
        assert 0 <= line.page < len(pages.images)


def words(pages) -> list[str]:
    return " ".join(line.text for line in pages.lines).split()


SAMPLES = {
    "headings": (
        "# Title #\n\nSome **bold** and *soft* and __strong__ _em_ text.\n## Sub {#anchor}\nBody\n",
        "Title Some bold and soft and strong em text. Sub Body",
    ),
    "links": (
        "See [the docs](https://x.org/a_(b)) and [the `lib`]({% link a/b.html %}?q=1) "
        "![a picture](p.png) <https://y.org> [ref][1].\n\n[1]: https://z.org\n",
        "See the docs and the lib https://y.org ref.",
    ),
    "html": (
        '<div class="a">\n<!-- hidden\nnote -->\nKeep <br/> this `<column-name>` and <name>.\n'
        "<TabItem value='x'\n label='y'>\n:::note Heads up\ninside\n:::\n</TabItem>\n</div>\n",
        "Keep this <column-name> and <name>. Heads up inside",
    ),
    "nested_lists": (
        "- one\n  - two\n    - three\n\n      still three\n1. four\n* five\n",
        "- one - two - three still three 1. four * five",
    ),
    "table": (
        "| a | b |\n|---|:-:|\n| `x | y` | p \\| q |\n|c|d|\n",
        "a b x | y p | q c d",
    ),
    "fence": (
        "Run:\n\n```sql\n# not a heading\nSELECT *  FROM t; -- **x**\n\n  | a |\n```\nDone\n",
        "Run: # not a heading SELECT * FROM t; -- **x** | a | Done",
    ),
    "unclosed_fence": ("a\n~~~\n<div> _b_\n", "a <div> _b_"),
    "quote": ("> Quoted [link](u)\n> goes on\n", "Quoted link goes on"),
    "crlf": ("# T\r\n\r\nline one\r\nline two\r\n", "T line one line two"),
    "frontmatter": (
        "---\ntitle: z\n---\nbody snake_case_name 2*3*4\n",
        "body snake_case_name 2*3*4",
    ),
    "unicode": ("naïve café → Ω ½ \u200b“q”\n", "naïve café → Ω ½ “q”"),
}


@pytest.mark.parametrize("name", SAMPLES)
def test_visible_words_and_offsets(name):
    text, expected = SAMPLES[name]
    pages = render(doc(text))
    assert words(pages) == expected.split()
    check_invariants(text, pages)


def test_exact_span_of_a_line():
    text = "## **Set** it\n"
    (line,) = render(doc(text)).lines
    assert line.text == "Set it"
    assert (line.source_start, line.source_end) == (text.index("Set"), text.index("it") + 2)


def test_long_url_wraps_without_loss():
    url = "https://example.org/" + "abcdefgh" * 80
    text = f"see {url} now\n"
    pages = render(doc(text))
    assert len(pages.lines) > 3
    assert "".join("".join(line.text.split()) for line in pages.lines) == f"see{url}now"
    check_invariants(text, pages)


def test_code_keeps_line_breaks_and_indent():
    pages = render(doc("```\nif x:\n    y = 1\n```\n"))
    first, second = pages.lines
    assert (first.text, second.text) == ("if x:", "y = 1")
    assert second.box[0] > first.box[0]


def test_heading_is_larger():
    head, body = render(doc("# Head\n\nbody\n")).lines
    assert head.box[3] - head.box[1] > body.box[3] - body.box[1]


def test_pages_break_and_images_have_ink():
    text = "".join(f"paragraph {i}\n\n" for i in range(80))
    pages = render(doc(text))
    assert len(pages.images) > 1
    assert {line.page for line in pages.lines} == set(range(len(pages.images)))
    for image in pages.images:
        assert image.shape == (PAGE_HEIGHT, PAGE_WIDTH) and image.dtype == np.uint8
        assert image.min() < 100
    check_invariants(text, pages)


def test_empty_document():
    for text in ("", "\n\n", "<!-- x -->"):
        pages = render(doc(text))
        assert pages.lines == () and pages.images == ()


def test_missing_glyphs_are_dropped_and_counted():
    pages = render(doc("ship it \U0001f680 now \U0001f680\n"))
    assert words(pages) == ["ship", "it", "now"]
    assert pages.dropped_chars == 2


def test_missing_assets_fail_clearly(monkeypatch, tmp_path):
    from docintel.scan import render as module

    monkeypatch.setattr(module, "ASSETS", tmp_path)
    module._font.cache_clear()
    try:
        with pytest.raises(FileNotFoundError, match=re.escape("DejaVu")):
            render(doc("x"))
    finally:
        module._font.cache_clear()
