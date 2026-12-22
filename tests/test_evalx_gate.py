import math
from dataclasses import replace
from pathlib import Path

import pytest

from docintel.evalx.gate import GateInputError, GateRecords, regression_gate

FIXTURES = Path(__file__).parent / "fixtures" / "eval"


def load(name):
    return GateRecords.load(FIXTURES / f"{name}.json")


def records(values, **changes):
    base = GateRecords("v", "bm25", 5, {f"q{i:03d}": v for i, v in enumerate(values)})
    return replace(base, **changes)


def test_same_results_pass():
    out = regression_gate(load("baseline"), load("same"))
    assert out.passed and out.delta == 0 and out.n == 20
    assert out.regressed == out.improved == ()
    assert out.band > 0
    assert out.min_detectable_drop == pytest.approx(
        min(5, math.floor(out.band * 20 + 1e-9) + 1) / 20
    )
    assert "smallest drop" in out.reason


def test_planted_regression_fails():
    out = regression_gate(load("baseline"), load("regressed"))
    assert not out.passed
    assert out.delta == pytest.approx(-0.35)
    assert out.regressed == tuple(f"q{i:02d}" for i in range(1, 8)) and out.improved == ()
    assert out.p_value == pytest.approx(0.5**7)


def test_mcnemar_fails_a_run_whose_mean_did_not_drop():
    # Six questions lose their only hit while twelve partial ones rise, so the mean is unchanged.
    base = records([0.5] * 6 + [0.5] * 12 + [1.0] * 2)
    cand = records([0.0] * 6 + [0.75] * 12 + [1.0] * 2)
    out = regression_gate(base, cand)
    assert out.delta == pytest.approx(0.0)
    assert not out.passed and len(out.regressed) == 6 and "McNemar" in out.reason


def test_mean_drop_fails_without_any_hit_being_lost():
    base = records([1.0] * 30)
    out = regression_gate(base, records([0.5] * 30))
    assert not out.passed and out.regressed == () and out.p_value == 1.0


def test_a_drop_inside_the_band_passes():
    base = records([1.0] * 50 + [0.0] * 50)
    cand = records([1.0] * 49 + [0.0] * 51)
    out = regression_gate(base, cand)
    assert out.passed and out.delta == pytest.approx(-0.01) and out.band > 0.01


def test_too_few_hits_to_ever_detect_is_said_out_loud():
    out = regression_gate(records([0.0] * 8), records([0.0] * 8))
    assert out.passed and out.min_detectable_drop is None
    assert "cannot detect" in out.reason


@pytest.mark.parametrize(
    "candidate",
    [
        records([1.0] * 9),
        records([1.0] * 11),
        records([1.0] * 10, arm="dense"),
        records([1.0] * 10, k=10),
        records([float("nan")] + [1.0] * 9),
    ],
)
def test_incomparable_runs_are_an_error_not_a_pass(candidate):
    with pytest.raises(GateInputError):
        regression_gate(records([1.0] * 10), candidate)


@pytest.mark.parametrize("text", ["", "[]", '{"arm": "bm25"}', '{"recall": 1}'])
def test_malformed_file_is_an_error(tmp_path, text):
    (tmp_path / "x.json").write_text(text, encoding="utf-8")
    with pytest.raises(GateInputError):
        GateRecords.load(tmp_path / "x.json")


def test_round_trip(tmp_path):
    original = load("baseline")
    original.save(tmp_path / "out.json")
    assert GateRecords.load(tmp_path / "out.json") == original
