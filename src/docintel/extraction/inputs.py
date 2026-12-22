"""The committed extraction inputs: documents, hand labels and the settings oracle."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from docintel._vendor.extract.score import Oracle, build_oracle
from docintel.contracts import Document

DATA_DIR = Path(__file__).resolve().parents[3] / "data" / "extraction"


@dataclass(frozen=True)
class ExtractionInputs:
    documents: tuple[Document, ...]
    """All 80 sections, each shaped so the scan path can render it."""
    hand_labels: dict[str, list[str]]
    """doc_id -> settings the section documents. 45 sections; an empty list is a real label."""
    absent_labels: dict[str, list[str]]
    """doc_id -> names the section documents that `duckdb_settings()` does not have."""
    oracle: Oracle

    @property
    def originals(self) -> dict[str, str]:
        return {d.doc_id: d.text for d in self.documents}


def _rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def load_inputs(data_dir: Path = DATA_DIR) -> ExtractionInputs:
    """Load and check the inputs. A document that no longer matches its hash is an error."""
    documents = []
    for meta in _rows(data_dir / "corpus.jsonl"):
        doc_id = meta["doc_id"]
        text = (data_dir / "documents" / f"{doc_id}.md").read_text(encoding="utf-8")
        # The manifest hashes the section without the newline added when it was written out.
        if hashlib.sha256(text.rstrip("\n").encode("utf-8")).hexdigest() != meta["sha256"]:
            raise ValueError(f"{doc_id}: document does not match the sha256 in corpus.jsonl")
        documents.append(
            Document(
                doc_id=doc_id,
                tool="duckdb",
                path=meta["source_path"],
                title=meta["heading_path"],
                url="",
                text=text,
            )
        )
    labels = _rows(data_dir / "recall_labels.jsonl")
    return ExtractionInputs(
        documents=tuple(documents),
        hand_labels={r["doc_id"]: r["documents"] for r in labels},
        absent_labels={r["doc_id"]: r["documented_not_in_binary"] for r in labels},
        oracle=build_oracle(
            _rows(data_dir / "settings.jsonl"), _rows(data_dir / "docs_reference.jsonl")
        ),
    )
