import json

import pytest

from docintel.extraction.providers import ContextOverflow, ProviderError
from docintel.extraction.run import extract_condition
from test_extraction_fakes import Scripted, answer, document, record

TEXT = "Set the memory_limit option to cap memory use."
GOOD = answer(record("memory_limit", "the memory_limit option"))
UNGROUNDED = answer(record("memory_limit", "words that are not in the text"))


def run(*script, text=TEXT):
    provider = Scripted(*script)
    rows = extract_condition([document("a", "original")], {"a": text}, provider, "ocr_s2")
    return rows[0], provider


def test_valid_first_pass_shows_the_recovered_text_and_names_the_prompt():
    row, provider = run(GOOD)
    assert row["outcome"] == "valid_first_pass"
    assert row["prompt"] == "v2-specified"
    assert row["condition"] == "ocr_s2"
    assert not row["repair_used"]
    assert [s["name"] for s in row["settings"]] == ["memory_limit"]
    assert provider.calls[0][1] == {"role": "user", "content": TEXT}


def test_one_repair_sees_errors_and_sums_tokens():
    row, provider = run(UNGROUNDED, GOOD)
    assert row["outcome"] == "valid_after_repair"
    assert row["repair_used"]
    assert (row["prompt_tokens"], row["completion_tokens"], row["latency_s"]) == (20, 10, 1.0)
    assert "verbatim" in provider.calls[1][-1]["content"]


@pytest.mark.parametrize(
    ("second", "outcome"),
    [
        (UNGROUNDED, "invalid_after_repair"),
        ("not json", "unparseable"),
        (('{"settings": [', "length"), "length_truncated"),
    ],
)
def test_never_valid(second, outcome):
    row, provider = run("not json", second)
    assert row["outcome"] == outcome
    assert row["settings"] == []
    assert row["validation_errors"]
    assert len(provider.calls) == 2


@pytest.mark.parametrize(
    ("unavailable", "outcome"), [(True, "provider_unavailable"), (False, "provider_error")]
)
def test_provider_down_still_yields_a_row(unavailable, outcome):
    row, _ = run(ProviderError("connection refused", unavailable=unavailable))
    assert row["outcome"] == outcome
    assert row["error"] == "connection refused"
    assert not row["repair_used"]


def test_provider_fails_on_the_repair():
    row, _ = run("not json", ProviderError("timed out"))
    assert row["outcome"] == "provider_error"
    assert row["repair_used"]


def test_empty_recovered_text_is_still_asked_about():
    row, _ = run(answer(), text="")
    assert row["outcome"] == "valid_first_pass"
    assert row["n_settings"] == 0


def test_missing_text_and_unknown_condition_are_refused_before_any_call():
    provider = Scripted()
    with pytest.raises(KeyError):
        extract_condition([document("a", "x")], {}, provider, "markdown")
    with pytest.raises(ValueError, match="condition"):
        extract_condition([document("a", "x")], {"a": "x"}, provider, "ocr_s9")
    assert provider.calls == []


def test_resume_keeps_answers_and_retries_outages(tmp_path):
    out = tmp_path / "rows.jsonl"
    docs = [document("a", TEXT), document("b", TEXT)]
    texts = {"a": TEXT, "b": TEXT}
    first = Scripted(GOOD, ProviderError("down", unavailable=True))
    extract_condition(docs, texts, first, "markdown", out_path=out)

    second = Scripted(GOOD)
    rows = extract_condition(docs, texts, second, "markdown", out_path=out)
    assert len(second.calls) == 1
    assert [r["outcome"] for r in rows] == ["valid_first_pass", "valid_first_pass"]
    saved = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert saved == rows


def test_resume_redoes_a_document_whose_text_changed(tmp_path):
    out = tmp_path / "rows.jsonl"
    docs = [document("a", TEXT)]
    extract_condition(docs, {"a": TEXT}, Scripted(GOOD), "ocr_s0", out_path=out)
    provider = Scripted(answer())
    rows = extract_condition(docs, {"a": TEXT + " more"}, provider, "ocr_s0", out_path=out)
    assert len(provider.calls) == 1
    assert rows[0]["n_settings"] == 0


@pytest.mark.parametrize(
    ("first", "outcome"),
    [(('{"settings": [', "length"), "length_truncated"), (UNGROUNDED, "invalid_after_repair")],
)
def test_no_room_for_the_repair_is_a_failed_answer_not_an_outage(first, outcome):
    row, _ = run(first, ContextOverflow("needs about 13581 tokens"))
    assert row["outcome"] == outcome
    assert row["error"] == "needs about 13581 tokens"
    assert row["repair_used"] and row["validation_errors"]


def test_no_room_for_the_first_question_stays_an_error():
    row, _ = run(ContextOverflow("needs about 13581 tokens"))
    assert row["outcome"] == "provider_error"


def test_resume_redoes_rows_made_with_other_options(tmp_path):
    out = tmp_path / "rows.jsonl"
    docs = [document("a", TEXT)]
    extract_condition(docs, {"a": TEXT}, Scripted(GOOD), "ocr_s0", out_path=out)
    provider = Scripted(answer())
    provider.options = {"num_ctx": 999}
    rows = extract_condition(docs, {"a": TEXT}, provider, "ocr_s0", out_path=out)
    assert len(provider.calls) == 1
    assert rows[0]["options"] == {"num_ctx": 999}
