import pytest

from ball_detection.preprocess.boxes import diameter_to_box
from ball_detection.preprocess.common import PreprocessError


@pytest.mark.parametrize("points, unclipped, clipped", [
    ((384, 459, 413, 433), (379, 426, 418, 466), (379, 426, 418, 466)),
    ((413, 433, 384, 459), (379, 426, 418, 466), (379, 426, 418, 466)),   # reversed endpoints
    ((59, 333, -27, 350), (-28, 297, 60, 386), (0, 297, 60, 386)),        # partly out left
    ((600, 470, 630, 500), (593, 463, 637, 507), (593, 463, 637, 479)),   # partly out bottom
])
def test_diameter_to_box(points, unclipped, clipped):
    assert diameter_to_box(points, clip=False) == unclipped
    assert diameter_to_box(points, clip=True) == clipped


@pytest.mark.parametrize("clip", [False, True])
def test_zero_length_diameter_is_error(clip):
    with pytest.raises(PreprocessError, match="empty box"):
        diameter_to_box((10, 10, 10, 10), clip=clip)


def test_box_entirely_outside_is_error_only_when_clipped():
    assert diameter_to_box((-50, 10, -40, 10), clip=False) == (-50, 5, -40, 15)
    with pytest.raises(PreprocessError, match="empty box"):
        diameter_to_box((-50, 10, -40, 10), clip=True)
