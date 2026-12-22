"""The on-disk layout shared by the index and query pipelines.

    index/CURRENT                  name of the version served when none is pinned
    index/restrictions.json        live narrowing of access, for every version
    index/<version>/manifest.json  what was built, and a sha256 of every other file
    index/<version>/chunks.jsonl   one chunk per line, in row order
    index/<version>/acl.jsonl      one access rule per chunk, in the same order
    index/<version>/bm25/          lexical index
    index/<version>/dense/         vectors

A version is written once. It is assembled in a hidden directory and renamed into place,
so an interrupted build is never loadable, and it is checked as a whole when loaded, so
parts of two builds are never served together.

`format` in the manifest says what the files mean. Format 2 stores lexical weights without
IDF; an older version cannot be loaded and has to be built again.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from docintel._vendor.rag.bm25 import BM25Index
from docintel._vendor.rag.chunking import Chunk
from docintel._vendor.rag.dense import DenseIndex
from docintel.acl.files import atomic_write, retry_while_busy
from docintel.acl.restrictions import RESTRICTIONS_FILE, RestrictionStore
from docintel.contracts import ChunkACL, IndexManifest

MANIFEST = "manifest.json"
CURRENT = "CURRENT"
FORMAT = 2
# Lower case, because Windows would let a version called "current" take CURRENT's place.
_RESERVED = {CURRENT.lower(), RESTRICTIONS_FILE, f"{RESTRICTIONS_FILE}.lock"}
# No trailing dot: Windows drops it, which would make "v1." a second name for "v1".
_VERSION = re.compile(r"[a-z0-9]([a-z0-9._-]{0,39}[a-z0-9_-])?")

log = logging.getLogger(__name__)


class IndexFormatError(ValueError):
    """The index cannot be read or written as asked."""


class UnknownVersionError(IndexFormatError):
    """No complete version of that name, or no current version."""


class IndexCorruptError(IndexFormatError):
    """A version exists but its files do not agree with each other or with the manifest."""


@dataclass(frozen=True)
class LoadedIndex:
    """Row `i` of every part describes the same chunk."""

    manifest: IndexManifest
    chunks: list[Chunk]
    acls: dict[str, ChunkACL]
    bm25: BM25Index
    dense: DenseIndex


def validate_version(version: str) -> str:
    if not _VERSION.fullmatch(version) or version in _RESERVED:
        raise IndexFormatError(
            f"invalid version name {version!r}: up to 41 of a-z 0-9 . _ -, "
            "starting with a letter or digit, not ending with a dot and not "
            f"one of {sorted(_RESERVED)}"
        )
    return version


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def source_sha(pairs: Sequence[tuple[str, str]]) -> str:
    digest = hashlib.sha256()
    for pair in pairs:
        # One JSON array per pair, so no choice of ids and texts can collide by shifting.
        digest.update(json.dumps(pair, ensure_ascii=False).encode("utf-8") + b"\n")
    return digest.hexdigest()


def _files(root: Path) -> dict[str, Path]:
    return {
        p.relative_to(root).as_posix(): p
        for p in sorted(root.rglob("*"))
        if p.is_file() and p != root / MANIFEST
    }


def _jsonl(rows: Sequence[dict]) -> bytes:
    return "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode("utf-8")


def check_new_version(index_dir: Path, version: str) -> Path:
    """The directory a new version would occupy. Lets a build fail before embedding."""
    final = Path(index_dir) / validate_version(version)
    if final.exists():
        raise IndexFormatError(f"version {version!r} already exists and is never overwritten")
    return final


def write_index(
    index_dir: Path,
    *,
    version: str,
    chunks: Sequence[Chunk],
    acls: Sequence[ChunkACL],
    bm25: BM25Index,
    dense: DenseIndex,
    embed_version: str,
    chunker: str,
    source_sha: str,
    make_current: bool = True,
) -> IndexManifest:
    final = check_new_version(index_dir, version)
    ids = [c.chunk_id for c in chunks]
    if not (ids == [a.chunk_id for a in acls] == bm25.chunk_ids == dense.chunk_ids):
        raise IndexFormatError("chunk ids differ between chunks, rules and search indexes")
    tmp = Path(index_dir) / f".build-{uuid.uuid4().hex}"
    tmp.mkdir(parents=True)
    try:
        (tmp / "chunks.jsonl").write_bytes(_jsonl([c.to_dict() for c in chunks]))
        (tmp / "acl.jsonl").write_bytes(_jsonl([a.to_dict() for a in acls]))
        bm25.save(tmp / "bm25")
        dense.save(tmp / "dense")
        manifest = IndexManifest(
            version=version,
            embed_model=dense.model_name,
            embed_version=embed_version,
            embed_dim=int(dense.vectors.shape[1]),
            chunker=chunker,
            n_chunks=len(ids),
            source_sha=source_sha,
            built_at=datetime.now(UTC).isoformat(),
            files={name: sha256_file(path) for name, path in _files(tmp).items()},
        )
        record = manifest.to_dict() | {"format": FORMAT}
        (tmp / MANIFEST).write_bytes(json.dumps(record, indent=2).encode("utf-8"))
        # Queries refuse an index without this file. Only the first build may write it: if it
        # is missing later, someone's withdrawals were lost, and a build must not hide that.
        if not _version_dirs(index_dir):
            RestrictionStore(Path(index_dir) / RESTRICTIONS_FILE).create()
        retry_while_busy(lambda: tmp.rename(final))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if make_current:
        set_current(index_dir, version)
    return manifest


def _read_manifest(index_dir: Path, version: str) -> IndexManifest:
    try:
        path = Path(index_dir) / validate_version(version) / MANIFEST
    except IndexFormatError as exc:
        raise UnknownVersionError(str(exc)) from None
    if not path.is_file():
        raise UnknownVersionError(f"no index version {version!r}")
    try:
        data = json.loads(path.read_bytes())
        written = data.pop("format", 1)
        manifest = IndexManifest.from_dict(data)
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        raise IndexCorruptError(f"{version}: unreadable manifest") from exc
    if written != FORMAT:
        raise IndexFormatError(
            f"version {version!r} has index format {written}, this code reads {FORMAT}: "
            "build a new one with `docintel index build --version NAME`"
        )
    if manifest.version != version:
        raise IndexCorruptError(f"{version}: manifest names version {manifest.version!r}")
    return manifest


def load_index(index_dir: Path, version: str) -> LoadedIndex:
    manifest = _read_manifest(index_dir, version)
    root = Path(index_dir) / version
    files = _files(root)
    if set(files) != set(manifest.files):
        differ = sorted(set(files) ^ set(manifest.files))
        raise IndexCorruptError(f"{version}: files added or missing: {differ}")
    for name, path in files.items():
        if sha256_file(path) != manifest.files[name]:
            raise IndexCorruptError(f"{version}: {name} does not match its checksum")

    def rows(name: str) -> list[dict]:
        return [json.loads(line) for line in (root / name).read_bytes().splitlines()]

    chunks = [Chunk.from_dict(row) for row in rows("chunks.jsonl")]
    rules = [ChunkACL.from_dict(row) for row in rows("acl.jsonl")]
    bm25 = BM25Index.load(root / "bm25")
    dense = DenseIndex.load(root / "dense")

    ids = [c.chunk_id for c in chunks]
    if not (ids == [r.chunk_id for r in rules] == bm25.chunk_ids == dense.chunk_ids):
        raise IndexCorruptError(f"{version}: chunk ids differ between the parts")
    if len(set(ids)) != len(ids):
        raise IndexCorruptError(f"{version}: duplicate chunk ids")
    if not len(ids) == manifest.n_chunks == bm25.weights.shape[0] == len(dense.vectors):
        raise IndexCorruptError(f"{version}: row counts differ from the manifest")
    if (dense.model_name, dense.vectors.shape[1]) != (manifest.embed_model, manifest.embed_dim):
        raise IndexCorruptError(f"{version}: vectors come from another model than the manifest")
    return LoadedIndex(manifest, chunks, {r.chunk_id: r for r in rules}, bm25, dense)


def read_current(index_dir: Path) -> str:
    path = Path(index_dir) / CURRENT
    try:
        text = retry_while_busy(path.read_bytes).decode("utf-8")
    except FileNotFoundError:
        raise UnknownVersionError("no current index version") from None
    return validate_version(text.strip())


def set_current(index_dir: Path, version: str) -> None:
    _read_manifest(index_dir, version)
    atomic_write(Path(index_dir) / CURRENT, f"{version}\n".encode())


def _version_dirs(index_dir: Path) -> list[Path]:
    root = Path(index_dir)
    if not root.is_dir():
        return []
    return [p for p in root.iterdir() if p.is_dir() and _VERSION.fullmatch(p.name)]


def list_versions(index_dir: Path) -> list[IndexManifest]:
    """Complete versions this code can read, oldest first. The others are logged and left
    out: one damaged version must not stop work on the rest, withdrawals above all."""
    found = []
    for path in _version_dirs(index_dir):
        if (path / MANIFEST).is_file():
            try:
                found.append(_read_manifest(index_dir, path.name))
            except IndexFormatError as exc:
                log.warning("skipping index version: %s", exc)
    return sorted(found, key=lambda m: (m.built_at, m.version))


def rule_files(index_dir: Path) -> list[Path]:
    """Every access rule file, including those of versions that cannot be loaded."""
    return [p / "acl.jsonl" for p in _version_dirs(index_dir) if (p / "acl.jsonl").is_file()]
