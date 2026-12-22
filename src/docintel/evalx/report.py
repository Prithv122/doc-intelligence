"""README tables generated from result files, so no number in the README is typed by hand.

Each table sits between ``<!-- generated:NAME:start -->`` and ``<!-- generated:NAME:end -->``,
where NAME is the result file it comes from: ``results/NAME.json``.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from pathlib import Path

from docintel.contracts import CONDITIONS
from docintel.evalx import stats

_METRICS = ("recall@5", "recall@10", "ndcg@10")


def scan_summary(rows_by_condition: Mapping[str, list[dict]], clusters: Mapping[str, str]) -> dict:
    """``scan.json``: each condition and arm with means and intervals.

    `rows_by_condition` holds the output of `retrieval.score_condition` per condition.
    """
    table = []
    for condition in sorted(rows_by_condition, key=CONDITIONS.index):
        rows = rows_by_condition[condition]
        for arm in sorted({r["arm"] for r in rows}):
            mine = [r for r in rows if r["arm"] == arm]
            entry = {
                "condition": condition,
                "arm": arm,
                "n": len(mine),
                "unreachable": sum(r["unreachable"] for r in mine),
            }
            for metric in _METRICS:
                values = {r["qid"]: r[metric] for r in mine}
                entry[metric] = asdict(stats.mean_interval(values, clusters))
            table.append(entry)
    return {"rows": table}


def scan_table(data: dict) -> str:
    return _table(
        ["Condition", "Arm", "Questions", "recall@5", "recall@10", "nDCG@10", "Unreachable"],
        [
            [
                r["condition"],
                r["arm"],
                r["n"],
                *(_with_interval(r[m]) for m in _METRICS),
                r["unreachable"],
            ]
            for r in data["rows"]
        ],
    )


def hypotheses_table(data: dict) -> str:
    return _table(
        ["Id", "Estimate", "95 % interval", "Supported", "Rule"],
        [
            [
                d["id"],
                f"{d['estimate']:+.3f}",
                f"[{d['low']:+.3f}, {d['high']:+.3f}]",
                _cell(d["supported"]),
                d["rule"],
            ]
            for d in data["hypotheses"]
        ],
    )


def acl_table(data: dict) -> str:
    pairs = data["pairs"]
    return _table(
        ["Check", "Result"],
        [
            ["Queries checked", f"{data['checked']:,}"],
            ["Forbidden chunks in a candidate set", data["candidate_leaks"]],
            ["Forbidden chunks in a result", data["result_leaks"]],
            ["Planted hole in the filter caught", _cell(data["control_caught"])],
            ["recall@10, filter before ranking", f"{data['recall_at_10_filter_before']:.3f}"],
            ["recall@10, filter afterwards", f"{data['recall_at_10_filter_after']:.3f}"],
            [
                "Fewer than 10 results only because of filtering afterwards",
                f"{data['short_lists_filter_after']} of {pairs} user and question pairs",
            ],
        ],
    )


def extraction_table(data: dict) -> str:
    """``extraction.json``: ``{"conditions": {condition: {doc_id: [tp, fp, fn]}}}``."""
    conditions = data["conditions"]
    return _table(
        ["Condition", "Documents", "Micro F1"],
        [
            [c, len(conditions[c]), _with_interval(asdict(stats.f1_interval(conditions[c])))]
            for c in sorted(conditions, key=CONDITIONS.index)
        ],
    )


_TABLES = {
    "scan": scan_table,
    "hypotheses": hypotheses_table,
    "acl_audit": acl_table,
    "extraction": extraction_table,
}


def build_tables(results_dir: Path) -> dict[str, str]:
    """A table for every result file that exists."""
    out = {}
    for name, render in _TABLES.items():
        path = Path(results_dir) / f"{name}.json"
        if path.exists():
            out[name] = render(json.loads(path.read_text(encoding="utf-8")))
    return out


def render_readme(text: str, tables: Mapping[str, str]) -> str:
    """Replace what is between each table's markers. A table with no markers is an error."""
    for name, table in tables.items():
        start, end = f"<!-- generated:{name}:start -->", f"<!-- generated:{name}:end -->"
        pattern = re.compile(f"{re.escape(start)}\n.*?{re.escape(end)}", re.DOTALL)
        text, count = pattern.subn(lambda _, s=start, t=table, e=end: f"{s}\n{t}\n{e}", text)
        if count != 1:
            raise ValueError(f"README needs exactly one pair of markers for {name!r}, got {count}")
    return text


def _with_interval(value: dict) -> str:
    return f"{value['estimate']:.3f} [{value['low']:.3f}, {value['high']:.3f}]"


def _cell(value: object) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, list | dict):
        return f"{len(value)} items"
    if isinstance(value, float):
        return f"{value:.3f}"
    return str(value)


def _table(header: Sequence[str], rows: Sequence[Sequence[object]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    out = ["| " + " | ".join(str(c).replace("|", "\\|") for c in row) + " |" for row in lines]
    out[1] = "|" + "---|" * len(header)
    return "\n".join(out)
