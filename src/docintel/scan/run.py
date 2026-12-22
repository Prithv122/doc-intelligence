"""One document or a corpus through a condition, resumable page by page."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from docintel.contracts import CONDITIONS, Document, PageReader, ScannedDocument, TextLine
from docintel.scan.align import align
from docintel.scan.assemble import assemble
from docintel.scan.degrade import DEGRADE_VERSION, LEVELS, degrade, page_seed, transform
from docintel.scan.render import RENDER_VERSION, RenderedPages, drawing_versions, render

Progress = Callable[[int, int, str, str], None]
"""Called as (done, total, doc_id, condition) after each document and condition."""


@dataclass(frozen=True)
class PageFailure:
    doc_id: str
    condition: str
    page: int
    """-1 when the whole document failed before any page was read."""
    error: str


@dataclass(frozen=True)
class CorpusScan:
    scans: dict[tuple[str, str], ScannedDocument]
    """(doc_id, condition) -> scan. Every pair asked for is present; see `failures`."""
    failures: tuple[PageFailure, ...]


def _forward(line: TextLine, matrix) -> TextLine:
    """A rendered line as it lies on the damaged page, for a reader that needs the truth."""
    x0, y0, x1, y1 = line.box
    corners = [matrix @ (x, y, 1) for x in (x0, x1) for y in (y0, y1)]
    xs, ys = [float(c[0]) for c in corners], [float(c[1]) for c in corners]
    return replace(line, box=(min(xs), min(ys), max(xs), max(ys)))


def _write(path: Path, data: dict) -> None:
    """Write through a temporary file, so a killed run never leaves half a page."""
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, suffix=".tmp")
    with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as file:
        json.dump(data, file, ensure_ascii=False)
    os.replace(temporary, path)


def _cached(path: Path) -> list[TextLine] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return [TextLine(**{**line, "box": tuple(line["box"])}) for line in data["lines"]]
    except FileNotFoundError:
        return None
    except (ValueError, KeyError, TypeError):
        return None


def _read_page(
    document: Document,
    rendered: RenderedPages,
    page: int,
    level_name: str,
    reader: PageReader,
    cache_dir: Path,
) -> list[TextLine]:
    level = LEVELS[level_name]
    image = rendered.images[page]
    seed = page_seed(document.doc_id, page, level.name)
    matrix = transform(image.shape, level, seed)
    key = {
        "doc_id": document.doc_id,
        "text": hashlib.sha256(document.text.encode()).hexdigest(),
        "page": page,
        "level": asdict(level),
        "reader": reader.name,
        "renderer": [RENDER_VERSION, *drawing_versions()],
        "degrade": DEGRADE_VERSION,
    }
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()
    path = Path(cache_dir) / f"{digest}.json"
    # The cache holds what the engine said, not the aligned lines, so a change to the
    # alignment does not mean reading every page again.
    lines = _cached(path)
    if lines is None:
        if prepare := getattr(reader, "prepare", None):
            prepare([_forward(t, matrix) for t in rendered.lines if t.page == page])
        lines = list(reader.read(degrade(image, level, seed)))
        _write(path, {"key": key, "lines": [asdict(line) for line in lines]})
    return align(lines, rendered.lines, matrix, page=page)


def _scan(
    document: Document,
    condition: str,
    reader: PageReader,
    cache_dir: Path,
    on_error: Callable[[int, Exception], None],
) -> ScannedDocument:
    if condition == "markdown":
        return ScannedDocument(document.doc_id, condition, (), document.text, ())
    rendered = render(document)
    if condition == "textlayer":
        return assemble(document.doc_id, condition, rendered.lines)
    level_name = condition.removeprefix("ocr_")
    lines: list[TextLine] = []
    for page in range(len(rendered.images)):
        try:
            lines += _read_page(document, rendered, page, level_name, reader, cache_dir)
        except ImportError:
            raise  # A missing engine fails every page: stop instead of recording them all.
        except Exception as error:
            on_error(page, error)
    return assemble(document.doc_id, condition, lines)


def _check(condition: str) -> None:
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition!r}; expected one of {CONDITIONS}")


def scan_document(
    document: Document, condition: str, reader: PageReader, cache_dir: Path
) -> ScannedDocument:
    """The text of `document` as recovered under `condition`. A page that fails raises."""
    _check(condition)

    def stop(page: int, error: Exception) -> None:
        raise error

    return _scan(document, condition, reader, cache_dir, stop)


def scan_corpus(
    documents: Sequence[Document],
    conditions: Sequence[str],
    reader: PageReader,
    cache_dir: Path,
    progress: Progress | None = None,
) -> CorpusScan:
    """Scan every document under every condition, carrying on past pages that fail.

    A failed page is left out of its document's text and listed in `failures`; it is not
    cached, so the next run tries it again. A caller must not score a run with failures.
    """
    for condition in conditions:
        _check(condition)
    scans: dict[tuple[str, str], ScannedDocument] = {}
    failures: list[PageFailure] = []
    total = len(documents) * len(conditions)
    for document in documents:
        for condition in conditions:

            def record(page: int, error: Exception, doc_id=document.doc_id, c=condition) -> None:
                failures.append(PageFailure(doc_id, c, page, f"{type(error).__name__}: {error}"))

            try:
                scan = _scan(document, condition, reader, cache_dir, record)
            except (ImportError, FileNotFoundError):
                raise  # Missing engine or fonts: a setup fault, not a bad document.
            except Exception as error:
                record(-1, error)
                scan = ScannedDocument(document.doc_id, condition, (), "", ())
            scans[document.doc_id, condition] = scan
            if progress:
                progress(len(scans), total, document.doc_id, condition)
    return CorpusScan(scans, tuple(failures))
