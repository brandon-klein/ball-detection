"""PNG loading via mlx-data and a minimal, deterministic PNG encoder."""

import struct
import zlib
from pathlib import Path

import mlx.data as dx
import numpy as np

from ball_detection.preprocess.common import IMAGE_HEIGHT, IMAGE_WIDTH, PreprocessError

_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def load_image(path: Path) -> np.ndarray:
    """Decode an image with mlx-data into an H x W x 3 uint8 array."""
    try:
        return dx.buffer_from_vector([{"f": str(path).encode()}]).load_image("f")[0]["f"]
    except RuntimeError as exc:
        raise PreprocessError(f"{path}: cannot load image ({exc})") from exc


def _chunk(kind: bytes, data: bytes) -> bytes:
    return (struct.pack(">I", len(data)) + kind + data
            + struct.pack(">I", zlib.crc32(kind + data)))


def encode_png(image: np.ndarray) -> bytes:
    """Encode an H x W x 3 uint8 array as a PNG with only IHDR, IDAT, IEND."""
    h, w, _ = image.shape
    rows = image.reshape(h, w * 3)
    filtered = rows.copy()
    filtered[:, 3:] = rows[:, 3:] - rows[:, :-3]  # uint8 wraps mod 256 = Sub filter
    raw = np.hstack([np.ones((h, 1), np.uint8), filtered]).tobytes()
    idat = zlib.compress(raw, 6)
    return (_SIGNATURE
            + _chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + _chunk(b"IDAT", idat)
            + _chunk(b"IEND", b""))


def resave_image(src: Path, dst: Path) -> None:
    """Re-save src as a minimal PNG at dst, verifying pixels are identical."""
    original = load_image(src)
    if original.shape != (IMAGE_HEIGHT, IMAGE_WIDTH, 3) or original.dtype != np.uint8:
        raise PreprocessError(
            f"{src}: expected shape ({IMAGE_HEIGHT}, {IMAGE_WIDTH}, 3) uint8, "
            f"got {original.shape} {original.dtype}")
    dst.write_bytes(encode_png(original))
    if not np.array_equal(load_image(dst), original):
        raise PreprocessError(f"{src}: re-saved image differs from original")
