"""Turn a clean rendered page into a worse scan of it, reproducibly."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import cv2
import numpy as np

DEGRADE_VERSION = "1"
"""Part of the OCR cache key. Bump it when the same level would give different pixels."""


@dataclass(frozen=True)
class DamageLevel:
    name: str
    rotation_deg: float = 0.0
    scale: float = 1.0
    blur_sigma: float = 0.0
    noise_sigma: float = 0.0
    jpeg_quality: int | None = None


LEVELS: dict[str, DamageLevel] = {
    level.name: level
    for level in (
        DamageLevel("s0"),
        DamageLevel("s1", 0.4, 0.7, 0.5, 8, 60),
        DamageLevel("s2", 0.8, 0.5, 0.7, 16, 40),
        DamageLevel("s3", 1.0, 0.45, 0.7, 18, 30),
    )
}


def page_seed(doc_id: str, page: int, level_name: str) -> int:
    """The same page gets the same damage in every process (`hash` is salted per run)."""
    digest = hashlib.sha256(f"{doc_id}\0{page}\0{level_name}".encode()).digest()
    return int.from_bytes(digest[:8], "big")


def _size(shape: tuple[int, ...], level: DamageLevel) -> tuple[int, int]:
    return round(shape[1] * level.scale), round(shape[0] * level.scale)


def _rotation(shape: tuple[int, ...], level: DamageLevel, seed: int) -> np.ndarray:
    sign = 1 if np.random.default_rng(seed).integers(2) else -1
    centre = (shape[1] / 2, shape[0] / 2)
    return cv2.getRotationMatrix2D(centre, sign * level.rotation_deg, 1.0)


def transform(shape: tuple[int, ...], level: DamageLevel, seed: int) -> np.ndarray:
    """The 2x3 affine from clean page pixels to pixels of `degrade`'s output."""
    width, height = _size(shape, level)
    scale = np.diag([width / shape[1], height / shape[0]])
    return scale @ _rotation(shape, level, seed)


def degrade(image: np.ndarray, level: DamageLevel, seed: int) -> np.ndarray:
    """Rotate, downscale, blur, add noise, then JPEG. The output is `level.scale` as large."""
    out = image.copy()
    if level.rotation_deg:
        out = cv2.warpAffine(
            out,
            _rotation(image.shape, level, seed),
            (image.shape[1], image.shape[0]),
            flags=cv2.INTER_LINEAR,
            borderValue=255,
        )
    if level.scale != 1:
        out = cv2.resize(out, _size(image.shape, level), interpolation=cv2.INTER_AREA)
    if level.blur_sigma:
        out = cv2.GaussianBlur(out, (0, 0), level.blur_sigma)
    if level.noise_sigma:
        # A second stream, so the noise does not depend on how the rotation sign was drawn.
        noise = np.random.default_rng([seed, 1]).normal(0, level.noise_sigma, out.shape)
        out = np.clip(out + noise, 0, 255).round().astype(np.uint8)
    if level.jpeg_quality is not None:
        ok, encoded = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, level.jpeg_quality])
        if not ok:
            raise RuntimeError("JPEG encoding failed")
        out = cv2.imdecode(encoded, cv2.IMREAD_GRAYSCALE)
    return out
