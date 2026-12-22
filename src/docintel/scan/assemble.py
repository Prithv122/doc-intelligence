"""Lines to paragraphs from geometry alone, the same way for every scanned condition."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise
from statistics import median

from docintel.contracts import ScannedDocument, TextLine

# Centre-to-centre distance, in line spacings, above which a new paragraph starts. A break is
# about 1.75 spacings.
_PARAGRAPH_PITCH = 1.35
_LEADING = 1.2


def _pitch(previous: TextLine, line: TextLine) -> float:
    return (line.box[1] + line.box[3] - previous.box[1] - previous.box[3]) / 2


def _line_spacing(lines: Sequence[TextLine], typical: float) -> float:
    """Distance between the centres of two wrapped lines, taken from the document itself.

    Not from box height alone: a detector pads its boxes, more so on a poor scan, while the
    centres stay where they were. Height is the limit when no paragraph has two lines.
    """
    gaps = sorted(_pitch(a, b) for a, b in pairwise(lines) if a.page == b.page)
    gaps = [g for g in gaps if g > 0.6 * typical]  # less is the same row
    return min([*gaps[len(gaps) // 10 :][:1], _LEADING * typical])


def assemble(doc_id: str, condition: str, lines: Sequence[TextLine]) -> ScannedDocument:
    """Join lines, already in reading order, into the document's recovered text.

    Lines of a paragraph are joined by a space and paragraphs by a blank line. A page
    break always ends a paragraph.
    """
    typical = median(t.box[3] - t.box[1] for t in lines) if lines else 0
    spacing = _line_spacing(lines, typical)
    parts: list[str] = []
    offsets: list[tuple[int, int]] = []
    length = 0
    previous: TextLine | None = None
    for line in lines:
        if previous is not None:
            pair = (line.box[3] - line.box[1] + previous.box[3] - previous.box[1]) / 2
            # Larger type, such as a heading, is spaced wider in proportion.
            limit = _PARAGRAPH_PITCH * spacing * max(1.0, pair / typical)
            new = line.page != previous.page or _pitch(previous, line) > limit
            joiner = "\n\n" if new else " "
            parts.append(joiner)
            length += len(joiner)
        parts.append(line.text)
        offsets.append((length, length + len(line.text)))
        length += len(line.text)
        previous = line
    return ScannedDocument(doc_id, condition, tuple(lines), "".join(parts), tuple(offsets))
