from docintel.evalx import hypotheses

QIDS = [f"q{i:02d}" for i in range(40)]
CLUSTERS = {q: q for q in QIDS}
ARMS = ("bm25", "dense", "hybrid_score_weighted")


def level(share):
    """Recall 1 for the first `share` of the questions, 0 for the rest."""
    return {q: float(i < share * len(QIDS)) for i, q in enumerate(QIDS)}


def scores(markdown, textlayer, s0, bm25_s2, dense_s2, s2):
    out = {
        "markdown": dict.fromkeys(ARMS, level(markdown)),
        "textlayer": dict.fromkeys(ARMS, level(textlayer)),
        "ocr_s0": dict.fromkeys(ARMS, level(s0)),
        "ocr_s2": {
            "bm25": level(bm25_s2),
            "dense": level(dense_s2),
            "hybrid_score_weighted": level(s2),
        },
    }
    return out


def f1_counts(clean, damaged):
    docs = [f"d{i}" for i in range(20)]
    return {
        "markdown": {d: (clean, 10 - clean, 10 - clean) for d in docs},
        "ocr_s2": {d: (damaged, 10 - damaged, 10 - damaged) for d in docs},
    }


def by_id(decisions):
    return {d["id"]: d for d in decisions}


def test_all_four_supported():
    out = by_id(
        hypotheses.decide(
            scores(1.0, 0.6, 0.55, bm25_s2=0.1, dense_s2=0.5, s2=0.5),
            CLUSTERS,
            f1_counts(10, 2),
        )
    )
    assert set(out) == {"H1", "H2", "H3", "H4"}
    assert all(d["supported"] for d in out.values())
    assert set(out["H1"]) == {"id", "estimate", "low", "high", "supported", "rule"}
    assert out["H1"]["estimate"] == 0.5
    assert out["H2"]["estimate"] == 0.35
    assert out["H3"]["estimate"] == 0.4
    assert out["H4"]["estimate"] == 0.3


def test_no_loss_supports_nothing():
    out = by_id(hypotheses.decide(scores(0.5, 0.5, 0.5, 0.5, 0.5, 0.5), CLUSTERS, f1_counts(5, 5)))
    assert not any(d["supported"] for d in out.values())


def test_h1_needs_both_the_interval_and_the_size():
    # Each of 40 questions loses the same 0.04: the interval excludes 0, the size is too small.
    data = scores(1.0, 1.0, 1.0, 1.0, 1.0, 1.0)
    data["ocr_s2"]["hybrid_score_weighted"] = dict.fromkeys(QIDS, 0.96)
    h1 = by_id(hypotheses.decide_retrieval(data, CLUSTERS))["H1"]
    assert h1["low"] > 0 and not h1["supported"]
    data["ocr_s2"]["hybrid_score_weighted"] = dict.fromkeys(QIDS, 0.95)
    assert by_id(hypotheses.decide_retrieval(data, CLUSTERS))["H1"]["supported"]


def test_a_difference_in_the_wrong_direction_is_not_support():
    # OCR costs more than structure here, and dense suffers more than bm25.
    out = by_id(
        hypotheses.decide_retrieval(
            scores(1.0, 0.95, 0.5, bm25_s2=0.9, dense_s2=0.2, s2=0.5), CLUSTERS
        )
    )
    assert out["H2"]["high"] < 0 and not out["H2"]["supported"]
    assert out["H3"]["high"] < 0 and not out["H3"]["supported"]
