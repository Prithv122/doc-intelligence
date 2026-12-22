"""The import rules of GUIDELINES.md, checked on the syntax tree of every module."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

SRC = Path(__file__).parent.parent / "src"
QUERY = "docintel.query_pipeline"
INDEX = "docintel.index_pipeline"
UNSAFE = f"{QUERY}.unsafe_post_filter"
QUERY_MAY_IMPORT = (
    "docintel.contracts",
    "docintel.acl",
    "docintel.index_format",
    "docintel._vendor.rag",
    QUERY,
)
PACKAGE_ONLY = {"docintel", "docintel._vendor"}


def within(name: str, prefix: str) -> bool:
    return name == prefix or name.startswith(prefix + ".")


def imported_names(source: str, module: str, is_package: bool) -> list[tuple[str, str]]:
    """(base, full) for every import anywhere in the file, including inside functions.

    A dynamic import with a literal name counts like a static one; one with a computed
    name is reported as `<dynamic>` because it cannot be checked.
    """
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found += [(a.name, a.name) for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parts = module.split(".")
                if not is_package:
                    parts = parts[:-1]
                parts = parts[: len(parts) - (node.level - 1)]
                base = ".".join([*parts, base] if base else parts)
            found += [(base, f"{base}.{a.name}") for a in node.names]
        elif isinstance(node, ast.Call):
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
            if name not in ("import_module", "__import__"):
                continue
            arg = node.args[0] if node.args else None
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                target = arg.value
                if target.startswith("."):
                    target = "<dynamic>"
                found.append((target, target))
            else:
                found.append(("<dynamic>", "<dynamic>"))
    return found


def violations(source: str, module: str, is_package: bool = False) -> list[str]:
    bad = []
    imports = imported_names(source, module, is_package)
    restricted = any(
        within(module, p) for p in (QUERY, INDEX, "docintel.scan", "docintel.extraction")
    )
    for base, full in imports:
        if base == "<dynamic>":
            if restricted:
                bad.append("computed dynamic import")
            continue
        if within(module, QUERY):
            if within(base, "importlib"):
                bad.append("importlib")
            target = full if base in PACKAGE_ONLY else base
            if within(target, "docintel") and not any(within(target, p) for p in QUERY_MAY_IMPORT):
                bad.append(f"query_pipeline imports {target}")
        names = (base, full)
        if within(module, INDEX) and any(within(n, QUERY) for n in names):
            bad.append("index_pipeline imports query_pipeline")
        outside = within(module, "docintel.scan") or within(module, "docintel.extraction")
        if outside and any(within(n, QUERY) or within(n, INDEX) for n in names):
            bad.append(f"{module} imports a pipeline")
        may_reach_unsafe = module == UNSAFE or within(module, "docintel.evalx")
        if not may_reach_unsafe and any(within(n, UNSAFE) for n in names):
            bad.append(f"{module} reaches the post-filter measurement code")
    return bad


def module_files():
    for path in sorted((SRC / "docintel").rglob("*.py")):
        parts = list(path.relative_to(SRC).with_suffix("").parts)
        is_package = parts[-1] == "__init__"
        if is_package:
            parts = parts[:-1]
        yield ".".join(parts), is_package, path


def test_source_tree_respects_the_boundaries():
    checked, bad = [], []
    for module, is_package, path in module_files():
        checked.append(module)
        source = path.read_text(encoding="utf-8")
        bad += [f"{module}: {v}" for v in violations(source, module, is_package)]
    assert f"{QUERY}.service" in checked and f"{INDEX}.build" in checked
    assert not bad, bad


@pytest.mark.parametrize(
    ("module", "source"),
    [
        (f"{QUERY}.service", "import docintel.index_pipeline"),
        (f"{QUERY}.service", "from docintel import index_pipeline"),
        (f"{QUERY}.service", "from docintel.config import get_settings"),
        (f"{QUERY}.service", "from ..index_pipeline import build_index"),
        (f"{QUERY}.service", "from .. import index_pipeline"),
        (f"{QUERY}.service", "def f():\n    from docintel import scan"),
        (f"{QUERY}.service", "import importlib"),
        (f"{QUERY}.service", "__import__('docintel.scan')"),
        (f"{QUERY}.service", "from .unsafe_post_filter import post_filter_query"),
        (f"{QUERY}.service", "from . import unsafe_post_filter"),
        ("docintel.api.app", "from docintel.query_pipeline import unsafe_post_filter"),
        (f"{INDEX}.build", "from docintel.query_pipeline import IndexQueryService"),
        (f"{INDEX}.build", "import_module(name)"),
        ("docintel.scan.render", "def f():\n    import docintel.index_pipeline"),
        ("docintel.extraction.run", "importlib.import_module('docintel.query_pipeline')"),
    ],
)
def test_checker_catches(module, source):
    assert violations(source, module)


@pytest.mark.parametrize(
    "source",
    [
        "from docintel.contracts import Hit",
        "from docintel import index_format",
        "from docintel._vendor.rag.fuse import fuse",
        "from .ranking import rank",
        "from docintel.acl import allowed_mask",
    ],
)
def test_checker_accepts(source):
    assert not violations(source, f"{QUERY}.service")
