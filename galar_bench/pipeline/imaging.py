"""Copied VERBATIM from endostudio/celery_worker/worker/imaging.py (blur score, wavelet hash, hamming)."""

import io

import numpy as np
from PIL import Image

HASH_SIDE = 8
WAVELET_SIDE = 64


def decode(jpeg: bytes) -> Image.Image:
    return Image.open(io.BytesIO(jpeg)).convert("RGB")


def blur_score(image: Image.Image) -> float:
    """Variance of the Laplacian: low variance means no edges, so nothing in focus."""
    grey = np.asarray(image.convert("L"), dtype=np.float32)
    laplacian = (
        -4 * grey[1:-1, 1:-1] + grey[:-2, 1:-1] + grey[2:, 1:-1] + grey[1:-1, :-2] + grey[1:-1, 2:]
    )
    return float(laplacian.var())


def whash(image: Image.Image) -> str:
    grey = np.asarray(
        image.convert("L").resize((WAVELET_SIDE, WAVELET_SIDE), Image.Resampling.LANCZOS),
        dtype=np.float32,
    )
    approximation = grey
    while approximation.shape[0] > HASH_SIDE:
        approximation = _haar_step(approximation)

    bits = approximation > np.median(approximation)
    value = 0
    for bit in bits.flatten():
        value = (value << 1) | int(bit)
    return f"{value:016x}"


def _haar_step(band: np.ndarray) -> np.ndarray:
    rows = (band[0::2, :] + band[1::2, :]) / 2
    return (rows[:, 0::2] + rows[:, 1::2]) / 2


def hamming(left: str, right: str) -> int:
    return bin(int(left, 16) ^ int(right, 16)).count("1")
