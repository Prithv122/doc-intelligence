"""The OCR engine, and a stand-in for tests that needs no model."""

from __future__ import annotations

import hashlib
import random
from collections.abc import Sequence
from functools import cached_property
from importlib.metadata import PackageNotFoundError, version

import numpy as np

from docintel.contracts import TextLine

DETECTOR = "PP-OCRv5_mobile_det"
RECOGNISER = "PP-OCRv5_mobile_rec"


def _version(package: str) -> str:
    try:
        return version(package)
    except PackageNotFoundError:  # without the `ocr` extra, only reading a page should fail
        return "none"


class PaddleReader:
    """PP-OCRv5 mobile on ONNX Runtime, one thread, so a machine runs one process per core.

    Paddle's own CPU kernels took over ten times as long per page here. Orientation and
    unwarping stages are off: pages are near upright."""

    def __init__(self) -> None:
        self._engine = None

    @cached_property
    def name(self) -> str:
        """Part of the cache key, so two engine versions never mix in one run."""
        found = "+".join(f"{p}={_version(p)}" for p in ("paddleocr", "paddlex", "onnxruntime"))
        return f"paddle:{DETECTOR}+{RECOGNISER}:{found}"

    def read(self, image: np.ndarray) -> list[TextLine]:
        if self._engine is None:
            # Imported here: the `ocr` extra is optional and loading the models is slow.
            from paddleocr import PaddleOCR

            self._engine = PaddleOCR(
                text_detection_model_name=DETECTOR,
                text_recognition_model_name=RECOGNISER,
                use_doc_orientation_classify=False,
                use_doc_unwarping=False,
                use_textline_orientation=False,
                engine="onnxruntime",
                engine_config={"intra_op_num_threads": 1},
            )
        if image.ndim == 2:
            image = np.stack([image] * 3, axis=-1)
        result = self._engine.predict(image)[0]
        lines = []
        for text, score, poly in zip(
            result["rec_texts"], result["rec_scores"], result["rec_polys"], strict=True
        ):
            points = np.asarray(poly, dtype=float)
            box = (*points.min(axis=0).tolist(), *points.max(axis=0).tolist())
            if text.strip():
                lines.append(TextLine(text=text, page=0, box=box, confidence=float(score)))
        return lines


class FakeReader:
    """Returns the true lines with seeded damage.

    An image alone says nothing about its text, so `run` hands the truth to `prepare`
    first, with boxes in the image's own pixels.
    """

    def __init__(
        self,
        seed: int = 0,
        char_error_rate: float = 0.02,
        drop_rate: float = 0.02,
        split_rate: float = 0.05,
    ) -> None:
        self.seed = seed
        self.char_error_rate = char_error_rate
        self.drop_rate = drop_rate
        self.split_rate = split_rate
        self.calls = 0
        self._truth: Sequence[TextLine] = ()

    @property
    def name(self) -> str:
        return f"fake:{self.seed}:{self.char_error_rate}:{self.drop_rate}:{self.split_rate}"

    def prepare(self, lines: Sequence[TextLine]) -> None:
        self._truth = lines

    def read(self, image: np.ndarray) -> list[TextLine]:
        self.calls += 1
        out: list[TextLine] = []
        for line in self._truth:
            digest = hashlib.sha256(f"{self.seed}\0{line.page}\0{line.text}".encode()).digest()
            rng = random.Random(digest)
            if rng.random() < self.drop_rate:
                continue
            x0, y0, x1, y1 = line.box
            pieces = [(line.text, x0, x1)]
            spaces = [i for i, c in enumerate(line.text) if c == " "]
            if spaces and rng.random() < self.split_rate:
                cut = rng.choice(spaces)
                at = x0 + (x1 - x0) * cut / len(line.text)
                pieces = [(line.text[:cut], x0, at - 2), (line.text[cut + 1 :], at + 2, x1)]
            for text, left, right in pieces:
                damaged = "".join(
                    rng.choice("abcdefghijklmnopqrstuvwxyz01")
                    if rng.random() < self.char_error_rate
                    else c
                    for c in text
                )
                out.append(TextLine(text=damaged, page=0, box=(left, y0, right, y1)))
        return out
