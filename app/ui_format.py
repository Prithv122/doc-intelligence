"""Pure functions between API replies and the screen."""

from __future__ import annotations

import re
from urllib.parse import urlsplit

_BARE_LINK = re.compile(r"www(?=\.)|https?(?=://)", re.IGNORECASE)
_SPECIAL = re.compile(r"([\\`*_{}\[\]()#+\-.!|<>~$:&=])")

CONDITION_LABELS = {
    "markdown": "Original markdown",
    "textlayer": "Text layer",
    "ocr_s0": "OCR, clean page",
    "ocr_s1": "OCR, light damage",
    "ocr_s2": "OCR, medium damage",
    "ocr_s3": "OCR, heavy damage",
}
PRIMARY_ARM = "hybrid_score_weighted"


def escape_markdown(text: str) -> str:
    """Make corpus text inert where the interface parses markdown."""
    # Bare web addresses become links even when escaped; a zero-width space stops that.
    text = _BARE_LINK.sub("\\g<0>\u200b", text)
    return _SPECIAL.sub(r"\\\1", text).replace("\n", " ")


def safe_url(url: str) -> str | None:
    """The link if it is an ordinary web address, else None."""
    try:
        parts = urlsplit(url)
    except ValueError:
        return None
    return url if parts.scheme in ("http", "https") and parts.netloc else None


def recall_rows(data) -> list[dict]:
    """Recall@5 of the primary arm from ``scan.json``, in the order of rising damage."""
    if not isinstance(data, dict):
        return []
    rows = {}
    for item in data.get("rows") or []:
        try:
            if item["arm"] != PRIMARY_ARM or item["condition"] not in CONDITION_LABELS:
                continue
            interval = item["recall@5"]
            rows[item["condition"]] = {
                "condition": item["condition"],
                "label": CONDITION_LABELS[item["condition"]],
                "mean": float(interval["estimate"]),
                "lo": float(interval["low"]),
                "hi": float(interval["high"]),
            }
        except (KeyError, TypeError, ValueError):
            continue
    return [rows[c] for c in CONDITION_LABELS if c in rows]


STAGES = (
    ("Lost structure", "markdown", "textlayer"),
    ("Misread characters", "textlayer", "ocr_s0"),
    ("Medium page damage", "ocr_s0", "ocr_s2"),
)


def stage_rows(recall: list[dict]) -> list[dict]:
    """Recall lost at each stage, as differences of the means.

    No intervals: a paired interval cannot be rebuilt from two separate ones.
    """
    means = {r["condition"]: r["mean"] for r in recall}
    return [
        {"label": label, "mean": means[before] - means[after]}
        for label, before, after in STAGES
        if before in means and after in means
    ]


_CLAIMS = {
    "H1": "Medium scan damage costs retrieval at least 5 points",
    "H2": "Lost structure costs more than misread characters on a clean scan",
    "H3": "Misreading hurts keyword search more than embedding search",
    "H4": "Medium scan damage costs extraction more than retrieval",
}


def hypothesis_rows(data) -> list[dict]:
    rows = []
    for item in (data.get("hypotheses") or []) if isinstance(data, dict) else []:
        try:
            rows.append(
                {
                    "Claim": _CLAIMS.get(item["id"], str(item["id"])),
                    "Difference": f"{float(item['estimate']):+.3f}",
                    "95 % interval": f"{float(item['low']):+.3f} to {float(item['high']):+.3f}",
                    "Supported": "Yes" if item["supported"] is True else "No",
                }
            )
        except (KeyError, TypeError, ValueError):
            continue
    return rows


def audit_verdict(data) -> tuple[str, str]:
    """("pass" | "fail" | "unknown", one sentence). Anything missing is never a pass."""
    try:
        checked = int(data["checked"])
        leaked = int(data["candidate_leaks"]) + int(data["result_leaks"])
    except (KeyError, TypeError, ValueError):
        return "unknown", "The audit file does not have the expected fields."
    if leaked:
        return "fail", f"{leaked} forbidden passages appeared across {checked:,} queries."
    if checked <= 0:
        return "unknown", "The audit ran no queries."
    caught = data.get("control_caught")
    if caught is False:
        return "fail", "The deliberately broken filter was not caught, so the audit proves nothing."
    clean = f"No forbidden passage in {checked:,} queries"
    if caught is not True:
        return "unknown", f"{clean}, but the file does not record the broken-filter control."
    return "pass", f"{clean}, and the broken filter was caught."
