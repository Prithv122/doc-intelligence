"""Markdown source to the text a reader would see, without losing where it came from.

Nothing is rewritten. Markup is only marked hidden, so every visible character is still
at its offset in the source, and the renderer's line spans are exact by construction.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class Block:
    """A run of visible text laid out together.

    `kind` is "text", "heading", "code", "row" or "break" (vertical space). `cells` holds
    source offsets; only table rows have more than one cell.
    """

    kind: str
    cells: list[list[int]] = field(default_factory=list)
    level: int = 0
    """Heading level."""
    indent: int = 0
    """Leading whitespace characters in the source, for list nesting."""


# Masks a character that is visible but must not be read as markup.
_LITERAL = "\x01"

_HTML_TAGS = (
    "a|abbr|b|blockquote|br|caption|center|code|col|colgroup|dd|details|div|dl|dt|em|figcaption|"
    "figure|font|h[1-6]|hr|i|iframe|img|input|kbd|li|mark|nav|ol|p|picture|pre|script|section|"
    "small|source|span|strong|style|sub|summary|sup|svg|table|tbody|td|tfoot|th|thead|tr|u|ul|video"
)
# Known HTML names and capitalised component names only: docs also write placeholders
# such as <column-name>, which a reader does see.
_TAG = re.compile(
    rf"</?(?:(?i:{_HTML_TAGS})|[A-Z][a-z]+[A-Za-z]*)(?=[\s/>])"
    r"""(?:"[^"]*"|'[^']*'|\{[^{}]*\}|[^<>"'{}])*>"""
)
_SPAN_ESCAPE_COMMENT = re.compile(
    r"(?P<tick>(?<!`)`+)(?!`)(?P<code>(?:[^\n]|\n(?![ \t]*\n))+?)(?<!`)(?P=tick)(?!`)"
    r"|(?P<escape>\\[\\`*_{}\[\]()#+\-.!|<>~])"
    r"|(?P<comment><!--.*?(?:-->|\Z))",
    re.DOTALL,
)
_IMAGE = re.compile(r"!\[[^\]]*\]\((?:[^()\n]|\([^()\n]*\))*\)")
_REFERENCE_DEF = re.compile(r"^ {0,3}\[([^\]\n]+)\]:[ \t]*\S.*$", re.MULTILINE)
_LINK = re.compile(
    r"\[(?P<label>(?:[^\[\]]|\[[^\[\]]*\])*)\]"
    r"(?:(?P<target>\((?:[^()]|\((?:[^()]|\([^()]*\))*\))*\))|\[(?P<ref>[^\]\n]*)\])"
)
_AUTOLINK = re.compile(r"<(?:https?://|mailto:)[^>\s]+>")
_ATTRIBUTES = re.compile(r"\{[:#][^}\n]*\}")
_EMPHASIS = (
    re.compile(r"(\*\*|~~)(?=\S)(?:[^\n]*?\S)??(\1)"),
    re.compile(r"(?<![\w_])(__)(?=\S)(?:[^\n]*?\S)??(__)(?![\w_])"),
    re.compile(r"(?<![*\w])(\*)(?=[^\s*])(?:[^*\n]*?[^\s*])??(\*)(?![*\w])"),
    re.compile(r"(?<![\w_])(_)(?=[^\s_])(?:[^\n]*?[^\s_])??(_)(?![\w_])"),
)

_QUOTE = re.compile(r" {0,3}(?:> ?)+")
_FENCE = re.compile(r"([ \t]*)(`{3,}(?=[^`]*$)|~{3,})")
_ITEM = re.compile(r"[ \t]*(?:[-*+]|\d{1,3}[.)])[ \t]")
_HEADING = re.compile(r" {0,3}(#{1,6})(?:[ \t]+|$)")
_CLOSING_HASHES = re.compile(r"[ \t]+#+[ \t]*$")
_RULE = re.compile(r"[ \t]*(?:([-*_])(?:[ \t]*\1){2,}|=+|--+)[ \t]*$")
_ADMONITION = re.compile(r"[ \t]*(?::{3,}[ \t]*[\w-]*|!{3}[ \t]*[\w-]+)")
_SEPARATOR = re.compile(
    r"[ \t]*(?=[^\n]*\|)\|?[ \t]*:?-+:?[ \t]*(?:\|[ \t]*:?-+:?[ \t]*)*\|?[ \t]*$"
)


@dataclass
class _Line:
    start: int
    """First offset after any blockquote markers."""
    end: int
    quote: int
    code: bool = False


class _Source:
    def __init__(self, text: str) -> None:
        self.text = text
        self.hidden = bytearray(len(text))
        self.mask = list(text)

    def hide(self, start: int, end: int) -> None:
        self.hidden[start:end] = b"\x01" * (end - start)
        for i in range(start, end):
            if self.mask[i] != "\n":
                self.mask[i] = " "

    def literal(self, start: int, end: int) -> None:
        for i in range(start, end):
            if self.mask[i] != "\n":
                self.mask[i] = _LITERAL

    def masked(self) -> str:
        return "".join(self.mask)

    def visible(self, start: int, end: int) -> list[int]:
        """Offsets of the shown characters in [start, end), outer whitespace trimmed."""
        offsets = [i for i in range(start, end) if not self.hidden[i]]
        while offsets and self.text[offsets[0]].isspace():
            offsets.pop(0)
        while offsets and self.text[offsets[-1]].isspace():
            offsets.pop()
        return offsets


def _split_lines(source: _Source) -> list[_Line]:
    """Find the lines, and hide fences, quote markers and front matter."""
    lines: list[_Line] = []
    position = 0
    fence: tuple[str, int] | None = None
    indented = in_list = False
    previous_blank = True
    raw_lines = source.text.split("\n")
    front_end = -1
    if raw_lines[0].rstrip() == "---":
        front_end = next((n for n, r in enumerate(raw_lines[1:], 1) if r.rstrip() == "---"), -1)

    for number, raw in enumerate(raw_lines):
        start, end = position, position + len(raw.rstrip("\r"))
        position += len(raw) + 1
        if number <= front_end:
            source.hide(start, end)
            lines.append(_Line(start, end, 0))
            continue

        quote = _QUOTE.match(source.text, start, end)
        depth = quote.group().count(">") if quote else 0
        if quote:
            source.hide(start, quote.end())
            start = quote.end()
        body = source.text[start:end]
        line = _Line(start, end, depth)
        lines.append(line)

        if fence:
            stripped = body.strip()
            if stripped.startswith(fence[0]) and not stripped.strip(fence[0][0]):
                fence = None
                source.hide(start, end)
            else:
                line.code = True
                # The fence's own indentation is layout, not part of the code.
                line.start += min(fence[1], len(body) - len(body.lstrip(" ")))
        elif opening := _FENCE.match(body):
            fence = (opening.group(2), len(opening.group(1)))
            source.hide(start, end)
        else:
            deep = body.startswith(("    ", "\t")) and bool(body.strip())
            indented = deep and not in_list and (indented or previous_blank)
            if indented:
                line.code = True
                line.start += 4 if body.startswith("    ") else 1
            elif _ITEM.match(body):
                in_list = True
            elif body.strip() and not body[0].isspace():
                in_list = False
        if line.code:
            source.literal(line.start, end)
        previous_blank = not body.strip()
    return lines


def _hide_inline(source: _Source) -> None:
    for m in _SPAN_ESCAPE_COMMENT.finditer(source.masked()):
        if m["comment"]:
            # Code lines are already masked, so a comment marker inside them never matches.
            source.hide(*m.span())
        elif m["escape"]:
            source.hide(m.start(), m.start() + 1)
            source.literal(m.start() + 1, m.end())
        else:
            source.hide(*m.span("tick"))
            source.hide(m.end("code"), m.end())
            source.literal(*m.span("code"))

    for m in _IMAGE.finditer(source.masked()):
        source.hide(*m.span())

    definitions = {m[1].lower() for m in _REFERENCE_DEF.finditer(source.masked())}
    for m in _REFERENCE_DEF.finditer(source.masked()):
        source.hide(*m.span())
    for m in _LINK.finditer(source.masked()):
        # Without a matching definition, a[0][1] in prose is not a link.
        if m["ref"] is not None and (m["ref"] or m["label"]).lower() not in definitions:
            continue
        source.hide(m.start(), m.start() + 1)
        source.hide(m.end("label"), m.end())

    for m in _AUTOLINK.finditer(source.masked()):
        source.hide(m.start(), m.start() + 1)
        source.hide(m.end() - 1, m.end())
        source.literal(m.start() + 1, m.end() - 1)
    for pattern in (_TAG, _ATTRIBUTES):
        for m in pattern.finditer(source.masked()):
            source.hide(*m.span())
    for pattern in _EMPHASIS:
        for m in pattern.finditer(source.masked()):
            source.hide(*m.span(1))
            source.hide(*m.span(2))


def _table_lines(masked: str, lines: list[_Line]) -> dict[int, bool]:
    """Line number -> whether it is the separator row, for every line of a table."""
    table: dict[int, bool] = {}

    def body(n: int) -> str:
        return "" if lines[n].code else masked[lines[n].start : lines[n].end]

    for n in range(len(lines)):
        if _SEPARATOR.match(body(n)):
            table[n] = True
            if n and "|" in body(n - 1):
                table.setdefault(n - 1, False)
            m = n + 1
            while m < len(lines) and "|" in body(m):
                table.setdefault(m, False)
                m += 1
        elif body(n).lstrip().startswith("|"):
            table.setdefault(n, False)
    return table


def parse(text: str) -> list[Block]:
    """The visible blocks of a markdown document, in source order."""
    source = _Source(text)
    lines = _split_lines(source)
    _hide_inline(source)
    masked = source.masked()
    table = _table_lines(masked, lines)

    blocks: list[Block] = []
    # The paragraph that a following soft-wrapped line continues, and its quote depth.
    open_text: Block | None = None
    open_quote = 0

    def add(block: Block) -> None:
        nonlocal open_text
        open_text = None
        if block.kind != "break" or (blocks and blocks[-1].kind != "break"):
            blocks.append(block)

    for number, line in enumerate(lines):
        start, end = line.start, line.end
        if line.code:
            offsets = [i for i in range(start, end)]
            while offsets and text[offsets[-1]].isspace():
                offsets.pop()
            add(Block("code", [offsets]))
            continue
        body = masked[start:end]
        if number in table:
            if table[number]:
                continue
            cells, left = [], start
            for i in [*(start + m.start() for m in re.finditer(r"\|", body)), end]:
                if cell := source.visible(left, i):
                    cells.append(cell)
                left = i + 1
            if cells:
                add(Block("row", cells))
            continue

        level = 0
        if heading := _HEADING.match(body):
            level = len(heading.group(1))
            source.hide(start, start + heading.end())
            if closing := _CLOSING_HASHES.search(body):
                source.hide(start + closing.start(), end)
        elif _RULE.match(body):
            source.hide(start, end)
        elif marker := _ADMONITION.match(body):
            source.hide(start, start + marker.end())
            add(Block("break"))

        offsets = source.visible(start, end)
        if not offsets:
            add(Block("break"))
        elif level:
            add(Block("heading", [offsets], level=level))
        else:
            item = _ITEM.match(body)
            if open_text and not item and line.quote == open_quote:
                # The newline before this line stands for the space between the two.
                open_text.cells[0] += [lines[number - 1].end, *offsets]
                continue
            indent = len(body) - len(body.lstrip())
            add(Block("text", [offsets], indent=indent))
            open_text, open_quote = blocks[-1], line.quote
    return blocks
