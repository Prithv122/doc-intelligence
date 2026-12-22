from __future__ import annotations

import re
import sys
from pathlib import Path

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

import ui_client
import ui_format


@pytest.mark.parametrize(
    "url,ok",
    [
        ("https://duckdb.org/docs", True),
        ("http://a.example/x", True),
        ("javascript:alert(1)", False),
        ("data:text/html,x", False),
        ("//evil.example", False),
        ("file:///etc/passwd", False),
        ("https://", False),
        ("", False),
    ],
)
def test_only_web_links(url, ok):
    assert (ui_format.safe_url(url) == url) if ok else ui_format.safe_url(url) is None


def test_markdown_and_html_are_escaped():
    out = ui_format.escape_markdown("![x](http://e) <img> **b** :red[t] $1$")
    # Every character that could start markup is preceded by a backslash.
    assert not re.search(r"(?<!\\)[!\[\]()<>*$:]", out)


def scan_row(condition, arm="hybrid_score_weighted", estimate=0.5):
    interval = {"estimate": estimate, "low": estimate - 0.1, "high": estimate + 0.1}
    return {"condition": condition, "arm": arm, "n": 3, "recall@5": interval}


def test_recall_rows_keep_condition_order_and_skip_bad_rows():
    data = {
        "rows": [
            scan_row("ocr_s0", estimate=0.5),
            scan_row("markdown", estimate=0.8),
            scan_row("markdown", arm="bm25", estimate=0.1),
            {"condition": "textlayer", "arm": "hybrid_score_weighted"},
        ]
    }
    rows = ui_format.recall_rows(data)
    assert [(r["condition"], r["mean"]) for r in rows] == [("markdown", 0.8), ("ocr_s0", 0.5)]
    assert ui_format.recall_rows({}) == [] and ui_format.recall_rows([1]) == []


def test_reads_what_the_evaluation_writes():
    from docintel.evalx.report import scan_summary

    scored = {"qid": "q", "arm": "hybrid_score_weighted", "unreachable": False}
    scored |= {"recall@5": 1.0, "recall@10": 1.0, "ndcg@10": 1.0}
    data = scan_summary({"markdown": [scored]}, {"q": "doc"})
    assert [r["mean"] for r in ui_format.recall_rows(data)] == [1.0]


def test_stage_losses_need_both_ends():
    recall = ui_format.recall_rows(
        {"rows": [scan_row("markdown", estimate=0.8), scan_row("textlayer", estimate=0.6)]}
    )
    (stage,) = ui_format.stage_rows(recall)
    assert stage["label"] == "Lost structure" and stage["mean"] == pytest.approx(0.2)


def test_tested_claims_are_in_words():
    row = {"id": "H1", "estimate": 0.2761, "low": 0.189, "high": 0.3684, "supported": True}
    (shown,) = ui_format.hypothesis_rows({"hypotheses": [row]})
    assert "scan damage" in shown["Claim"] and shown["Supported"] == "Yes"
    assert shown["Difference"] == "+0.276" and shown["95 % interval"] == "+0.189 to +0.368"
    assert ui_format.hypothesis_rows({"hypotheses": [{"id": "H1"}]}) == []


def test_audit_verdict():
    good = {"checked": 10, "candidate_leaks": 0, "result_leaks": 0, "control_caught": True}
    assert ui_format.audit_verdict(good)[0] == "pass"
    assert ui_format.audit_verdict({**good, "result_leaks": 1})[0] == "fail"
    assert ui_format.audit_verdict({**good, "control_caught": False})[0] == "fail"
    assert ui_format.audit_verdict({**good, "checked": 0})[0] == "unknown"
    del good["control_caught"]
    assert ui_format.audit_verdict(good)[0] == "unknown"
    assert ui_format.audit_verdict({})[0] == "unknown"


def api(handler):
    return ui_client.Api(
        httpx.Client(transport=httpx.MockTransport(handler), base_url="http://api")
    )


def test_client_sends_the_token_and_maps_errors():
    seen = []

    def handler(request):
        seen.append(request.headers.get("authorization"))
        if request.url.path == "/results/scan":
            return httpx.Response(404, json={"detail": "none"})
        if request.url.path == "/me":
            return httpx.Response(401, json={"detail": "x"})
        if request.url.path == "/auth/login":
            return httpx.Response(429, json={"detail": "slow"}, headers={"Retry-After": "9"})
        raise httpx.ConnectError("no")

    client = api(handler)
    assert client.result("tok", "scan") is None
    with pytest.raises(ui_client.SignedOut):
        client.me("tok")
    with pytest.raises(ui_client.ApiError, match="9 seconds"):
        client.login("a", "b")
    with pytest.raises(ui_client.ApiError, match="Cannot reach"):
        client.versions("tok")
    assert seen[0] == "Bearer tok"
