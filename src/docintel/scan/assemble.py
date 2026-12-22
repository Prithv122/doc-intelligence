"""Lines to paragraphs from geometry alone, the same way for every scanned condition."""

from __future__ import annotations

from collections.abc import Sequence
from statistics import median

from docintel.contracts import ScannedDocument, TextLine

# Centre-to-centre distance, in line heights, above which a new paragraph starts. A wrapped
# line is about 1.2 apart, a paragraph break about 2.
_PARAGRAPH_PITCH = 1.6


def assemble(doc_id: str, condition: str, lines: Sequence[TextLine]) -> ScannedDocument:
    """Join lines, already in reading order, into the document's recovered text.

    Lines of a paragraph are joined by a space and paragraphs by a blank line. A page
    break always ends a paragraph.
    """
    typical = median(t.box[3] - t.box[1] for t in lines) if lines else 0
    parts: list[str] = []
    offsets: list[tuple[int, int]] = []
    length = 0
    previous: TextLine | None = None
    for line in lines:
        if previous is not None:
            pitch = (line.box[1] + line.box[3] - previous.box[1] - previous.box[3]) / 2
            pair = (line.box[3] - line.box[1] + previous.box[3] - previous.box[1]) / 2
            new = line.page != previous.page or pitch > _PARAGRAPH_PITCH * max(typical, pair)
            joiner = "\n\n" if new else " "
            parts.append(joiner)
            length += len(joiner)
        parts.append(line.text)
        offsets.append((length, length + len(line.text)))
        length += len(line.text)
        previous = line
    return ScannedDocument(doc_id, condition, tuple(lines), "".join(parts), tuple(offsets))
