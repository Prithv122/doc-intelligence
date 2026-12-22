import numpy as np
import pytest

from docintel.evalx import stats


def ids(n):
    return [f"q{i:03d}" for i in range(n)]


def singletons(n):
    return {q: q for q in ids(n)}


def test_document_clusters_are_connected_components():
    clusters = stats.document_clusters(
        {"q1": ["a"], "q2": ["a", "b"], "q3": ["b"], "q4": ["c"], "q5": ["c", "c"]}
    )
    assert clusters["q1"] == clusters["q2"] == clusters["q3"]
    assert clusters["q4"] == clusters["q5"] != clusters["q1"]


def test_document_clusters_reject_question_without_evidence():
    with pytest.raises(ValueError):
        stats.document_clusters({"q1": []})


def test_identical_inputs_give_zero_interval():
    a = {q: float(i % 2) for i, q in enumerate(ids(40))}
    out = stats.paired_diff(a, dict(a), singletons(40))
    assert (out.estimate, out.low, out.high) == (0.0, 0.0, 0.0)
    assert not out.excludes_zero


def test_constant_shift_gives_zero_width():
    b = {q: (i % 3) / 4 for i, q in enumerate(ids(30))}
    a = {q: v + 0.25 for q, v in b.items()}
    out = stats.paired_diff(a, b, singletons(30))
    assert out.estimate == pytest.approx(0.25)
    assert out.high - out.low == pytest.approx(0.0, abs=1e-12)
    assert out.excludes_zero


def test_clustering_widens_the_interval_when_cluster_members_agree():
    qids = ids(100)
    b = dict.fromkeys(qids, 0.0)
    a = {q: float((i // 5) % 2) for i, q in enumerate(qids)}
    by_question = stats.paired_diff(a, b, singletons(100))
    by_document = stats.paired_diff(a, b, {q: f"d{i // 5}" for i, q in enumerate(qids)})
    assert by_document.estimate == by_question.estimate == pytest.approx(0.5)
    assert by_document.high - by_document.low > 1.5 * (by_question.high - by_question.low)


def test_interval_matches_the_normal_approximation_for_independent_questions():
    values = np.random.default_rng(0).integers(0, 2, 400).astype(float)
    a = dict(zip(ids(400), values, strict=True))
    out = stats.paired_diff(a, dict.fromkeys(a, 0.0), singletons(400))
    half = 1.96 * values.std() / np.sqrt(400)
    assert out.low == pytest.approx(values.mean() - half, abs=0.01)
    assert out.high == pytest.approx(values.mean() + half, abs=0.01)


def test_same_seed_same_interval():
    a = {q: float(i % 3 == 0) for i, q in enumerate(ids(50))}
    b = dict.fromkeys(a, 0.0)
    assert stats.paired_diff(a, b, singletons(50)) == stats.paired_diff(a, b, singletons(50))


@pytest.mark.parametrize(
    "a, b, clusters",
    [
        ({"q1": 1.0}, {"q2": 1.0}, {"q1": "q1"}),
        ({"q1": float("nan")}, {"q1": 1.0}, {"q1": "q1"}),
        ({}, {}, {}),
        ({"q1": 1.0}, {"q1": 1.0}, {"q1": "q1", "q2": "q2"}),
    ],
)
def test_bad_input_is_rejected(a, b, clusters):
    with pytest.raises(ValueError):
        stats.paired_diff(a, b, clusters)


def test_diff_of_diffs():
    qids = ids(20)
    one = dict.fromkeys(qids, 1.0)
    half = dict.fromkeys(qids, 0.5)
    zero = dict.fromkeys(qids, 0.0)
    out = stats.diff_of_diffs(one, zero, half, zero, singletons(20))
    assert out.estimate == pytest.approx(0.5)
    assert out.low == pytest.approx(0.5)


def test_micro_f1_is_a_ratio_of_sums_not_a_mean_of_ratios():
    counts = {"a": (9, 1, 0), "b": (0, 0, 1)}
    assert stats.micro_f1(counts) == pytest.approx(18 / 20)


def test_micro_f1_diff_identical_and_mismatched():
    counts = {f"d{i}": (i % 4, 1, i % 2) for i in range(1, 20)}
    out = stats.f1_diff(counts, dict(counts))
    assert (out.estimate, out.low, out.high) == (0.0, 0.0, 0.0)
    with pytest.raises(ValueError):
        stats.f1_diff(counts, {"other": (1, 0, 0)})
    with pytest.raises(ValueError):
        stats.micro_f1({"a": (-1, 0, 0)})


def test_relative_drop_comparison():
    docs = {f"d{i}": (10, 0, 0) for i in range(10)}
    half = {d: (5, 5, 5) for d in docs}
    qids = ids(20)
    one = dict.fromkeys(qids, 1.0)
    most = dict.fromkeys(qids, 0.75)
    out = stats.relative_drop_comparison(docs, half, one, most, singletons(20))
    assert (out.estimate, out.low, out.high) == pytest.approx((0.25, 0.25, 0.25))


def test_relative_drop_needs_a_nonzero_start():
    qids = ids(4)
    zero = dict.fromkeys(qids, 0.0)
    with pytest.raises(ValueError):
        stats.relative_drop_comparison(
            {"d": (1, 0, 0)}, {"d": (1, 0, 0)}, zero, zero, singletons(4)
        )


def test_mean_interval():
    values = dict.fromkeys(ids(10), 0.5)
    out = stats.mean_interval(values, singletons(10))
    assert (out.estimate, out.low, out.high) == (0.5, 0.5, 0.5)
