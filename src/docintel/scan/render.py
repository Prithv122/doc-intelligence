"""Draw a markdown document as letter pages and record where every line came from."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass
from functools import cache, lru_cache
from pathlib import Path

import numpy as np
import PIL
from PIL import Image, ImageDraw, ImageFont

from docintel.contracts import Document, TextLine
from docintel.scan.markup import Block, parse

RENDER_VERSION = "1"
"""Part of the OCR cache key. Bump it on any change that moves a pixel or a span."""

PAGE_WIDTH, PAGE_HEIGHT = 1275, 1650
"""US letter at 150 dpi."""
MARGIN = 100

ASSETS = Path(__file__).resolve().parents[3] / "assets"
_SANS, _MONO = "DejaVuSans.ttf", "DejaVuSansMono.ttf"
_BODY_SIZE, _CODE_SIZE = 22, 19
_HEADING_SIZES = {1: 36, 2: 32, 3: 28}
_SMALL_HEADING_SIZE = 25
_LEADING = 1.2
# Wide enough that `assemble` can tell a new paragraph from a wrapped line.
_PARAGRAPH_GAP = 24
_INDENT_PX, _MAX_INDENT_PX = 12, 400
_CELL_GAP = "    "


@dataclass(frozen=True)
class RenderedPages:
    images: tuple[np.ndarray, ...]
    """One uint8 grey array of shape (PAGE_HEIGHT, PAGE_WIDTH) per page."""
    lines: tuple[TextLine, ...]
    dropped_chars: int
    """Visible characters left off the page because the font has no glyph for them."""


@lru_cache(maxsize=16)
def _font(name: str, size: int) -> ImageFont.FreeTypeFont:
    path = ASSETS / name
    if not path.is_file():
        raise FileNotFoundError(f"font not found: {path} (the repo's assets/ folder is needed)")
    return ImageFont.truetype(str(path), size, layout_engine=ImageFont.Layout.BASIC)


@cache
def drawing_versions() -> tuple[str, ...]:
    """What else decides the pixels: the drawing library and the two font files."""
    fonts = (hashlib.sha256((ASSETS / f).read_bytes()).hexdigest()[:16] for f in (_SANS, _MONO))
    return (PIL.__version__, *fonts)


def _glyph(font: ImageFont.FreeTypeFont, char: str) -> tuple:
    mask = font.getmask(char)
    return mask.size, bytes(mask), font.getlength(char)


@cache
def _has_glyph(name: str, char: str) -> bool:
    font = _font(name, _BODY_SIZE)
    # A character the font lacks draws exactly like a code point nothing defines.
    return _glyph(font, char) != _glyph(font, "\U000ffffd")


class _Canvas:
    def __init__(self) -> None:
        self.images: list[Image.Image] = []
        self.lines: list[TextLine] = []
        self.y = MARGIN
        self.gap = 0
        self.dropped = 0

    def draw(self, chars: list[tuple[str, int]], font: ImageFont.FreeTypeFont, x: float) -> None:
        text = "".join(c for c, _ in chars)
        height = sum(font.getmetrics())
        top = self.y + (self.gap if self.images else 0)
        if not self.images or top + height > PAGE_HEIGHT - MARGIN:
            self.images.append(Image.new("L", (PAGE_WIDTH, PAGE_HEIGHT), 255))
            top = MARGIN
        ImageDraw.Draw(self.images[-1]).text((x, top), text, font=font, fill=0)
        self.lines.append(
            TextLine(
                text=text,
                page=len(self.images) - 1,
                box=(x, top, x + font.getlength(text), top + height),
                source_start=chars[0][1],
                source_end=chars[-1][1] + 1,
            )
        )
        self.y = top + round(height * _LEADING)
        self.gap = 0


def _characters(text: str, block: Block, font_name: str, canvas: _Canvas) -> list[tuple[str, int]]:
    """The drawable (character, source offset) pairs of one block."""
    out: list[tuple[str, int]] = []
    for number, cell in enumerate(block.cells):
        if number and out:
            out += [(c, out[-1][1]) for c in _CELL_GAP]
        for offset in cell:
            char = text[offset]
            if char.isspace():
                if block.kind == "code":
                    out += [(" ", offset)] * (4 if char == "\t" else 1)
                elif out and out[-1][0] != " ":
                    out.append((" ", offset))
            elif unicodedata.category(char).startswith("C"):
                continue
            elif _has_glyph(font_name, char):
                out.append((char, offset))
            else:
                canvas.dropped += 1
    return out


def _wrap(
    chars: list[tuple[str, int]], font: ImageFont.FreeTypeFont, width: float
) -> list[list[tuple[str, int]]]:
    """Greedy word wrap by measured width; a word wider than the line is cut."""
    text = "".join(c for c, _ in chars)
    lines: list[list[tuple[str, int]]] = []
    start = end = 0

    def emit(a: int, b: int) -> None:
        piece = text[a:b]
        a += len(piece) - len(piece.lstrip())
        b -= len(piece) - len(piece.rstrip())
        if a < b:
            lines.append(chars[a:b])

    for token in re.finditer(r" +|[^ ]+", text):
        if token.group().isspace() or font.getlength(text[start : token.end()]) <= width:
            end = token.end()
            continue
        emit(start, end)
        start = token.start()
        while font.getlength(text[start : token.end()]) > width:
            cut = start + 1
            while font.getlength(text[start : cut + 1]) <= width:
                cut += 1
            emit(start, cut)
            start = cut
        end = token.end()
    emit(start, end)
    return lines


def render(document: Document) -> RenderedPages:
    """Lay the visible text of `document` out on pages. A document with none has no pages."""
    canvas = _Canvas()
    previous = "break"
    for block in parse(document.text):
        if block.kind == "break" or (previous != block.kind and {previous, block.kind} & {"code"}):
            canvas.gap = _PARAGRAPH_GAP
        previous = block.kind
        if block.kind == "break":
            continue
        name, size = _SANS, _BODY_SIZE
        if block.kind == "code":
            name, size = _MONO, _CODE_SIZE
        elif block.kind == "heading":
            size = _HEADING_SIZES.get(block.level, _SMALL_HEADING_SIZE)
            canvas.gap = _PARAGRAPH_GAP
        font = _font(name, size)
        chars = _characters(document.text, block, name, canvas)

        leading = block.indent
        if block.kind == "code":
            if not chars:
                canvas.gap = _PARAGRAPH_GAP
                continue
            leading = next((n for n, (c, _) in enumerate(chars) if c != " "), len(chars))
            chars = chars[leading:]
            indent = leading * font.getlength(" ")
        else:
            indent = leading * _INDENT_PX
        x = MARGIN + min(indent, _MAX_INDENT_PX)
        for line in _wrap(chars, font, PAGE_WIDTH - MARGIN - x):
            canvas.draw(line, font, x)
        if block.kind == "heading":
            canvas.gap = _PARAGRAPH_GAP

    return RenderedPages(
        images=tuple(np.asarray(image, dtype=np.uint8).copy() for image in canvas.images),
        lines=tuple(canvas.lines),
        dropped_chars=canvas.dropped,
    )
