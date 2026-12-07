import numpy as np
import pytest
from helpers import with_text_chunks

from ball_detection.preprocess.pngio import encode_png

_IMAGES = [
    ("SetA/a1.png", 10, "0.1"),
    ("SetA/a2.png", 20, "0.1"),
    ("SetA/a3.png", 30, "0.1"),
    ("SetA/orphan.png", 60, "0.1"),
    ("false/SetB/n1.png", 40, "0.1"),
    ("false/SetB/n2.png", 40, "0.2"),
    ("false/SetB/Game1/n3.png", 50, "0.1"),
]

_SET_A_ROWS = [
    "a1.png;1;x;Ball;384;459;413;433;ball",
    "a1.png;1;x;HardBall",
    "a1.png;1;x;Cross;335;57;335;57;cross",
    "a2.png;1;x;Ball;100;200;100;180;ball",
    "a2.png;1;x;Ball;300;200;300;180;ball",
    "a3.png;1;x;Ball;59;333;-27;350;ball",
    "gone.png;1;x;Ignore",
    "missing.png;1;x;Ball;1;2;3;4;ball",
]

_SET_B_ROWS = [
    "n1.png;1;x;NoBall",
    "n2.png;1;x;NoBall",
    "n3.png;1;x;NoBall",
]


def _csv(rows):
    return ("\r\n".join(rows) + "\r\n\r\n").encode()


@pytest.fixture
def fixture_tree(tmp_path):
    root = tmp_path / "tree"
    for rel, value, pitch in _IMAGES:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        png = encode_png(np.full((480, 640, 3), value, np.uint8))
        path.write_bytes(with_text_chunks(png, {"pitch": pitch, "roll": "0.0"}))
    (root / "SetA/labels.csv").write_bytes(_csv(_SET_A_ROWS))
    # Reading these would be a hard error, so a passing test proves they're ignored.
    (root / "SetA/labels.csv.backup").write_bytes(_csv(["a1.png;1;x;NoBall"]))
    (root / "SetA/labels - Kopie.csv").write_bytes(_csv(["a1.png;1;x;NoBall"]))
    (root / "false/SetB/labels.csv").write_bytes(_csv(_SET_B_ROWS))
    return root
