"""Exact-duplicate detection by hashing mlx-data decoded pixels."""

import hashlib
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import mlx.data as dx
import numpy as np

from ball_detection.preprocess.common import IMAGE_HEIGHT, IMAGE_WIDTH, PreprocessError
from ball_detection.preprocess.labels import Sample


@dataclass(frozen=True)
class DedupStats:
    dropped_duplicate: int
    dropped_duplicate_conflict: int


def hash_images(root: Path, originals: Sequence[str]) -> dict[str, str]:
    """Map each original path to the SHA-256 hex of its decoded array bytes."""
    if not originals:
        return {}
    buffer = dx.buffer_from_vector(
        [{"rel": rel.encode(), "file": rel.encode()} for rel in originals])
    stream = buffer.to_stream().load_image("file", prefix=f"{root}/").prefetch(
        16, os.cpu_count() or 1)
    hashes: dict[str, str] = {}
    try:
        for sample in stream:
            rel = bytes(sample["rel"]).decode()
            image = sample["file"]
            if image.shape != (IMAGE_HEIGHT, IMAGE_WIDTH, 3) or image.dtype != np.uint8:
                raise PreprocessError(
                    f"{rel}: expected shape ({IMAGE_HEIGHT}, {IMAGE_WIDTH}, 3) uint8, "
                    f"got {image.shape} {image.dtype}")
            hashes[rel] = hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest()
    except RuntimeError as exc:
        raise PreprocessError(str(exc)) from exc
    return hashes


def drop_exact_duplicates(
    samples: Sequence[Sample], hashes: Mapping[str, str],
) -> tuple[list[Sample], DedupStats]:
    """Keep one sample per identical-pixel group; drop groups with conflicting labels."""
    groups: dict[str, list[Sample]] = {}
    for sample in samples:
        groups.setdefault(hashes[sample.original], []).append(sample)
    keep: set[str] = set()
    duplicate = conflict = 0
    for group in groups.values():
        if len({s.ball for s in group}) > 1:
            conflict += len(group)
        else:
            keep.add(min(s.original for s in group))
            duplicate += len(group) - 1
    kept = [s for s in samples if s.original in keep]
    return kept, DedupStats(dropped_duplicate=duplicate, dropped_duplicate_conflict=conflict)
