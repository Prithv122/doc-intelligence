import pytest

from docintel._vendor.extract.score import build_oracle
from docintel.extraction.inputs import load_inputs
from docintel.extraction.providers import ProviderReply
from docintel.extraction.run import extract_condition
from docintel.extraction.score import edit_distance, micro_scores, score_condition
from test_extraction_fakes import Scripted, answer, record


def setting(name, *aliases):
    return {"name": name, "aliases": list(aliases), "input_type": "VARCHAR", "scope": "GLOBAL"}


ORACLE = build_oracle(
    [
        setting("memory_limit", "max_memory"),
        setting("max_memory"),
        setting("threads"),
        setting("s3_region"),
    ],
    [],
)
LABELS = {"d1": ["max_memory", "threads"], "d2": ["s3_region"], "d3": []}
ORIGINALS = {
    "d1": "Set memory_limit and `threads` to bound\nresource use.",
    "d2": "The s3_region setting picks the region.",
    "d3": "Nothing to configure here at all.",
}


def row(doc_id, *names, outcome="valid_first_pass", evidence="Set memory_limit and"):
    return {
        "doc_id": doc_id,
        "condition": "ocr_s2",
        "outcome": outcome,
        "settings": [record(n, evidence) for n in names],
    }


def score(rows, labels=LABELS, **kw):
    return score_condition(rows, labels, ORACLE, ORIGINALS, **kw)


def test_three_documents_by_hand():
    # d1: max_memory resolves to memory_limit (hit), "threds" is one edit from threads
    #     (false positive, garbled), threads is missed.            tp 1, fp 1, fn 1
    # d2: s3_region (hit), made_up_setting (false positive).       tp 1, fp 1, fn 0
    # d3: nothing expected, nothing predicted: no counts.          tp 0, fp 0, fn 0
    # P = 2/4, R = 2/3, F1 = 2*2 / (2*2 + 2 + 1) = 4/7
    result = score(
        [
            row("d1", "max_memory", "threds"),
            row("d2", "s3_region", "made_up_setting", evidence="not in the original"),
            row("d3"),
        ]
    )
    d1, d2, d3 = (result.documents[d] for d in ("d1", "d2", "d3"))
    assert (d1.tp, d1.fp, d1.fn, d1.garbled, d1.hallucinated) == (1, 1, 1, 1, 0)
    assert (d2.tp, d2.fp, d2.fn, d2.garbled, d2.hallucinated) == (1, 1, 0, 0, 1)
    assert (d3.tp, d3.fp, d3.fn, d3.quoted) == (0, 0, 0, 0)
    assert result.scores.precision == 0.5
    assert result.scores.recall == pytest.approx(2 / 3)
    assert result.scores.f1 == pytest.approx(4 / 7)
    assert (result.total("in_source"), result.total("quoted")) == (2, 4)
    assert result.evidence_in_source == 0.5


def test_evidence_is_compared_after_collapsing_whitespace_only():
    rows = [row("d1", "threads", evidence="to bound resource use"), row("d2"), row("d3")]
    assert score(rows).documents["d1"].in_source == 1
    rows[0] = row("d1", "threads", evidence="and threads to bound")  # backticks lost
    assert score(rows).documents["d1"].in_source == 0


def test_both_spellings_of_an_alias_count_once():
    result = score([row("d1", "memory_limit", "max_memory", "threads"), row("d2"), row("d3")])
    assert (result.documents["d1"].tp, result.documents["d1"].fp) == (2, 0)


def test_failed_extraction_counts_as_an_empty_prediction():
    result = score([row("d1", outcome="unparseable"), row("d2", "s3_region"), row("d3")])
    d1 = result.documents["d1"]
    assert (d1.tp, d1.fp, d1.fn, d1.failed) == (0, 0, 2, True)


def test_a_setting_the_labeller_found_missing_from_the_binary_is_not_counted():
    rows = [row("d1"), row("d2", "s3_region", "old_name"), row("d3")]
    result = score(rows, absent_labels={"d2": ["old_name"]})
    assert (result.documents["d2"].fp, result.documents["d2"].hallucinated) == (0, 0)


def test_unlabelled_rows_are_left_out_and_reported():
    result = score([row("d1"), row("d2"), row("d3"), row("zz", "threads")])
    assert result.unlabelled == ("zz",)
    assert "zz" not in result.documents


@pytest.mark.parametrize(
    "rows",
    [
        [row("d1"), row("d2")],
        [row("d1"), row("d1"), row("d2"), row("d3")],
        [row("d1", outcome="provider_error"), row("d2"), row("d3")],
        [row("d1") | {"condition": "markdown"}, row("d2"), row("d3")],
    ],
    ids=["missing row", "duplicate row", "no answer", "mixed conditions"],
)
def test_incomplete_or_mixed_runs_are_refused(rows):
    with pytest.raises(ValueError):
        score(rows)


def test_no_counts_means_no_score():
    assert micro_scores([]).f1 is None


def test_edit_distance():
    assert edit_distance("threads", "threads") == 0
    assert edit_distance("threads", "thread5") == 1
    assert edit_distance("s3_region", "s3regi0n") == 2
    assert edit_distance("", "abc") == 3


@pytest.fixture(scope="module")
def inputs():
    return load_inputs()


def test_committed_inputs(inputs):
    assert len(inputs.documents) == 80
    assert len(inputs.hand_labels) == 45
    assert len(inputs.oracle.settings) == 280
    assert set(inputs.hand_labels) <= set(inputs.originals)
    assert all(inputs.oracle.resolve(n) for names in inputs.hand_labels.values() for n in names)


def test_changed_document_is_refused(inputs, tmp_path):
    import shutil

    from docintel.extraction.inputs import DATA_DIR

    shutil.copytree(DATA_DIR, tmp_path / "x")
    path = tmp_path / "x" / "documents" / "extension-0001.md"
    path.write_text("changed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="extension-0001"):
        load_inputs(tmp_path / "x")


class Perfect(Scripted):
    """Answers from the hand labels, quoting the start of whatever it is shown."""

    def __init__(self, inputs, empty=False):
        super().__init__()
        self.by_text = {d.text: inputs.hand_labels.get(d.doc_id, []) for d in inputs.documents}
        self.empty = empty

    def complete(self, messages, schema):
        text = messages[1]["content"]
        names = [] if self.empty else self.by_text[text]
        # The vendored schema refuses a name listed twice.
        content = answer(*(record(n, text[:60]) for n in dict.fromkeys(names)))
        return ProviderReply(content, "stop", 1, 1, 0.0, self.model)


@pytest.mark.parametrize(("empty", "f1"), [(False, 1.0), (True, 0.0)])
def test_perfect_and_empty_providers_on_the_real_documents(inputs, empty, f1):
    rows = extract_condition(inputs.documents, inputs.originals, Perfect(inputs, empty), "markdown")
    assert len(rows) == 80
    assert {r["outcome"] for r in rows} == {"valid_first_pass"}
    result = score_condition(
        rows, inputs.hand_labels, inputs.oracle, inputs.originals, inputs.absent_labels
    )
    assert result.scores.f1 == f1
    assert result.evidence_in_source == (None if empty else 1.0)
