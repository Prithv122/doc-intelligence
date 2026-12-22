"""Fail the nightly run when recall on a fixed question set has got worse.

Two rules, and either one fails the run:

1. The mean recall@k fell by more than the baseline's own bootstrap noise band.
2. An exact one-sided McNemar test on hit / no-hit pairs says that questions which lost every
   gold chunk outnumber those that gained one by more than a fair coin would (alpha 0.05).

The second rule reuses the paired gate of my llm-eval-harness repository (`evalh/gate.py`):
both runs answer the same questions, so only the questions that changed carry information.
The first is kept because a fall that leaves every hit in place is invisible to the second.

A pass is not proof of no regression. `GateResult.min_detectable_drop` says how large a drop
has to be before either rule fires, in the case most favourable to the gate: whole questions
going from fully found to not found, and none improving.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

from docintel.evalx import stats

_EPS = 1e-12


class GateInputError(ValueError):
    """The runs cannot be compared, or a file is malformed. Never a pass."""


@dataclass(frozen=True)
class GateRecords:
    """Per-question recall@k of one run."""

    index_version: str
    arm: str
    k: int
    recall: Mapping[str, float]

    @classmethod
    def load(cls, path: Path) -> GateRecords:
        try:
            return cls._from(json.loads(Path(path).read_text(encoding="utf-8")))
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            raise GateInputError(f"cannot read gate records {path}: {exc!r}") from exc

    @classmethod
    def load_all(cls, path: Path) -> dict[str, GateRecords]:
        """One run scored in several search modes, by mode."""
        try:
            found = [cls._from(d) for d in json.loads(Path(path).read_text(encoding="utf-8"))]
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            raise GateInputError(f"cannot read gate records {path}: {exc!r}") from exc
        return {r.arm: r for r in found}

    @classmethod
    def _from(cls, data: Mapping) -> GateRecords:
        return cls(
            index_version=str(data["index_version"]),
            arm=str(data["arm"]),
            k=int(data["k"]),
            recall={str(q): float(v) for q, v in data["recall"].items()},
        )

    @staticmethod
    def save_all(records: Iterable[GateRecords], path: Path) -> None:
        text = json.dumps([asdict(r) for r in records], indent=1) + "\n"
        Path(path).write_text(text, encoding="utf-8", newline="\n")

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        text = json.dumps(asdict(self), indent=1, sort_keys=True) + "\n"
        path.write_text(text, encoding="utf-8", newline="\n")


@dataclass(frozen=True)
class GateResult:
    passed: bool
    delta: float
    """Candidate mean minus baseline mean; negative is a loss."""
    band: float
    n: int
    regressed: tuple[str, ...]
    """Questions with a hit in the baseline and none now."""
    improved: tuple[str, ...]
    reason: str
    p_value: float
    min_detectable_drop: float | None
    """None when no drop at all could fail the gate."""


def regression_gate(
    baseline: GateRecords,
    candidate: GateRecords,
    *,
    clusters: Mapping[str, str] | None = None,
    alpha: float = 0.05,
) -> GateResult:
    """Compare a candidate run with its baseline.

    `clusters` (see `stats.document_clusters`) widens the noise band where questions share a
    document; without it every question is resampled on its own. The index version may differ,
    since a new index is what is being tested.
    """
    if (baseline.arm, baseline.k) != (candidate.arm, candidate.k):
        raise GateInputError(
            f"baseline is {baseline.arm} at k={baseline.k}, "
            f"candidate is {candidate.arm} at k={candidate.k}"
        )
    base, cand = baseline.recall, candidate.recall
    if base.keys() != cand.keys():
        missing, extra = sorted(base.keys() - cand.keys()), sorted(cand.keys() - base.keys())
        raise GateInputError(f"question ids differ: missing {missing[:5]}, extra {extra[:5]}")
    if clusters is None:
        clusters = {q: q for q in base}
    try:
        delta = stats.paired_diff(cand, base, clusters).estimate
        band = stats.noise_band(base, clusters, alpha=alpha)
    except ValueError as exc:
        raise GateInputError(str(exc)) from exc

    n = len(base)
    regressed = tuple(sorted(q for q in base if base[q] > 0 and cand[q] == 0))
    improved = tuple(sorted(q for q in base if base[q] == 0 and cand[q] > 0))
    p_value = _mcnemar_p(len(regressed), len(improved))
    detectable = _min_detectable_drop(n, sum(v > 0 for v in base.values()), band, alpha)

    failures = []
    if -delta > band + _EPS:
        failures.append(f"mean recall@{baseline.k} fell {-delta:.3f}, noise band is {band:.3f}")
    if p_value < alpha:
        failures.append(
            f"McNemar p={p_value:.3g}: {len(regressed)} questions lost their hit, "
            f"{len(improved)} gained one"
        )
    reason = "; ".join(failures) or (
        f"mean change {delta:+.3f} within noise band {band:.3f}; {len(regressed)} lost, "
        f"{len(improved)} gained"
    )
    if detectable is None:
        reason += f"; with {n} questions the gate cannot detect any drop from this baseline"
    else:
        reason += f"; smallest drop it could detect at n={n}: {detectable:.3f}"
    return GateResult(
        passed=not failures,
        delta=delta,
        band=band,
        n=n,
        regressed=regressed,
        improved=improved,
        reason=reason,
        p_value=p_value,
        min_detectable_drop=detectable,
    )


RegressionGate = regression_gate


def _mcnemar_p(regressed: int, improved: int) -> float:
    """P(X >= regressed) for X ~ Binomial(regressed + improved, 1/2)."""
    total = regressed + improved
    if total == 0:
        return 1.0
    return sum(math.comb(total, i) for i in range(regressed, total + 1)) / 2**total


def _min_detectable_drop(n: int, hits: int, band: float, alpha: float) -> float | None:
    """Fewest hit-to-miss questions that fail either rule, as a share of n."""
    for lost in range(1, hits + 1):
        if lost / n > band + _EPS or _mcnemar_p(lost, 0) < alpha:
            return lost / n
    return None
