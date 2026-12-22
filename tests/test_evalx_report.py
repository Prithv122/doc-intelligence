import json

import pytest

from docintel.evalx import report

README = """# Sample

## Scan study
<!-- generated:scan:start -->
| Condition | Arm | Questions | recall@5 | recall@10 | nDCG@10 | Unreachable |
|---|---|---|---|---|---|---|
| markdown | bm25 | 4 | 0.750 [0.750, 0.750] | 1.000 [1.000, 1.000] | 0.500 [0.500, 0.500] | 0 |
| ocr_s2 | bm25 | 4 | 0.250 [0.250, 0.250] | 0.500 [0.500, 0.500] | 0.250 [0.250, 0.250] | 1 |
<!-- generated:scan:end -->

## Hypotheses
<!-- generated:hypotheses:start -->
| Id | Estimate | 95 % interval | Supported | Rule |
|---|---|---|---|---|
| H1 | +0.500 | [+0.400, +0.600] | yes | rule one |
| H2 | -0.010 | [-0.100, +0.080] | no | rule two |
<!-- generated:hypotheses:end -->

## Access control
<!-- generated:acl_audit:start -->
| Measure | Value |
|---|---|
| candidate leaks | 0 |
| checked | 320 |
| examples | 0 items |
| passed | yes |
<!-- generated:acl_audit:end -->

## Extraction
<!-- generated:extraction:start -->
| Condition | Documents | Micro F1 |
|---|---|---|
| markdown | 2 | 1.000 [1.000, 1.000] |
<!-- generated:extraction:end -->
"""


def rows(recall5, recall10, ndcg, unreachable=0):
    return [
        {
            "qid": f"q{i}",
            "arm": "bm25",
            "recall@5": recall5,
            "recall@10": recall10,
            "ndcg@10": ndcg,
            "unreachable": i < unreachable,
        }
        for i in range(4)
    ]


@pytest.fixture
def results(tmp_path):
    clusters = {f"q{i}": f"q{i}" for i in range(4)}
    scan = report.scan_summary(
        {"ocr_s2": rows(0.25, 0.5, 0.25, 1), "markdown": rows(0.75, 1.0, 0.5)}, clusters
    )
    decisions = [
        {
            "id": "H1",
            "estimate": 0.5,
            "low": 0.4,
            "high": 0.6,
            "supported": True,
            "rule": "rule one",
        },
        {
            "id": "H2",
            "estimate": -0.01,
            "low": -0.1,
            "high": 0.08,
            "supported": False,
            "rule": "rule two",
        },
    ]
    files = {
        "scan": scan,
        "hypotheses": {"hypotheses": decisions},
        "acl_audit": {"checked": 320, "candidate_leaks": 0, "examples": [], "passed": True},
        "extraction": {"conditions": {"markdown": {"a": [1, 0, 0], "b": [2, 0, 0]}}},
    }
    for name, data in files.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")
    return tmp_path


def test_regenerating_reproduces_the_readme(results):
    assert report.render_readme(README, report.build_tables(results)) == README


def test_a_typed_number_is_overwritten(results):
    edited = README.replace("0.750 [", "0.990 [")
    assert report.render_readme(edited, report.build_tables(results)) == README


def test_missing_results_leave_their_block_alone(results):
    (results / "scan.json").unlink()
    tables = report.build_tables(results)
    assert "scan" not in tables
    assert report.render_readme(README, tables) == README


def test_missing_marker_is_an_error(results):
    with pytest.raises(ValueError, match="scan"):
        report.render_readme("# nothing here\n", report.build_tables(results))
