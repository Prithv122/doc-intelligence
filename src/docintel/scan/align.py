"""Tie each recognised line to the rendered line it sits on, by position only.

A matched line takes the rendered line's whole source span. Narrowing it by x range is
deliberately not done: hidden markup makes source offsets far from proportional to width,
so a box that holds half a line would often get the wrong half.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from statistics import median

import numpy as np

from docintel.contracts import TextLine

_MIN_OVERLAP = 0.5


def map_back(box: tuple[float, float, float, float], matrix: np.ndarray) -> tuple:
    """A detector box on the damaged page, as a box on the clean page.

    The detector's box is the upright hull of a tilted line, so on a long line it is much
    taller than the line. The tilt is known, so the line's own size is solved for.
    """
    x0, y0, x1, y1 = box
    scale = np.hypot(matrix[0, 0], matrix[1, 0])
    cos = abs(matrix[0, 0]) / scale
    sin = abs(matrix[1, 0]) / scale
    hull_w, hull_h = x1 - x0, y1 - y0
    width = max((hull_w * cos - hull_h * sin) / (cos * cos - sin * sin), 1.0) / scale
    height = max((hull_h * cos - hull_w * sin) / (cos * cos - sin * sin), 1.0) / scale
    centre = np.linalg.solve(matrix[:, :2], [(x0 + x1) / 2, (y0 + y1) / 2] - matrix[:, 2])
    cx, cy = float(centre[0]), float(centre[1])
    half_w, half_h = float(width) / 2, float(height) / 2
    return (cx - half_w, cy - half_h, cx + half_w, cy + half_h)


def _match(line: TextLine, rendered: Sequence[TextLine]) -> TextLine:
    x0, y0, x1, y1 = line.box
    overlaps = []
    for truth in rendered:
        u0, v0, u1, v1 = truth.box
        high = min(y1, v1) - max(y0, v0)
        wide = min(x1, u1) - max(x0, u0)
        if high > 0 and wide > 0:
            overlaps.append((high / min(y1 - y0, v1 - v0), wide, high / (v1 - v0), truth))
    if not overlaps:
        return line
    best = max(overlaps, key=lambda o: (o[0], o[1]))
    if best[0] < _MIN_OVERLAP:
        return line
    # A box tall enough to cover several lines was merged by the detector: take them all.
    covered = [best[3], *(o[3] for o in overlaps if o[2] >= _MIN_OVERLAP)]
    return replace(
        line,
        source_start=min(t.source_start for t in covered),
        source_end=max(t.source_end for t in covered),
    )


def _reading_order(lines: list[TextLine]) -> list[TextLine]:
    """Group into rows by vertical centre, then read each row left to right."""
    if not lines:
        return []
    tolerance = 0.5 * median(line.box[3] - line.box[1] for line in lines)
    rows: list[list[TextLine]] = []
    last = float("-inf")
    for line in sorted(lines, key=lambda t: t.box[1] + t.box[3]):
        centre = (line.box[1] + line.box[3]) / 2
        if centre - last > tolerance:
            rows.append([])
        rows[-1].append(line)
        last = centre
    return [line for row in rows for line in sorted(row, key=lambda t: t.box[0])]


def align(
    recognised: Sequence[TextLine],
    rendered: Sequence[TextLine],
    matrix: np.ndarray,
    *,
    page: int,
) -> list[TextLine]:
    """Recognised lines of one page, in reading order, in clean page pixels.

    `matrix` is the clean-to-damaged affine. A line on no rendered line keeps span -1.
    """
    on_page = [t for t in rendered if t.page == page]
    moved = [
        replace(line, page=page, box=map_back(line.box, matrix), source_start=-1, source_end=-1)
        for line in recognised
    ]
    return [_match(line, on_page) for line in _reading_order(moved)]
