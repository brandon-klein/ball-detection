"""Conversion of diameter labels into square bounding boxes."""

import math

from .common import IMAGE_HEIGHT, IMAGE_WIDTH, PreprocessError


def diameter_to_box(
    points: tuple[int, int, int, int], clip: bool
) -> tuple[int, int, int, int]:
    """Return the square box (x1, y1, x2, y2) whose diagonal is the given diameter.

    `points` holds the two diameter endpoints as (ax, ay, bx, by). The box is
    centred on the diameter's midpoint with half-side equal to its radius,
    rounded outwards to whole pixels. With `clip`, the box is limited to the
    image. Raises PreprocessError if the resulting box is empty.
    """
    a, b, c, d = points
    cx = (a + c) / 2
    cy = (b + d) / 2
    r = math.hypot(c - a, d - b) / 2
    x1 = math.floor(cx - r)
    y1 = math.floor(cy - r)
    x2 = math.ceil(cx + r)
    y2 = math.ceil(cy + r)
    if clip:
        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(IMAGE_WIDTH - 1, x2)
        y2 = min(IMAGE_HEIGHT - 1, y2)
    if x1 >= x2 or y1 >= y2:
        raise PreprocessError(f"empty box from diameter {points}")
    return x1, y1, x2, y2
