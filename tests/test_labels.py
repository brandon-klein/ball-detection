import pytest

from ball_detection.preprocess.common import PreprocessError
from ball_detection.preprocess.labels import LabelRow, parse_label_file


def write(p, text):
    p.write_bytes(text.replace("\n", "\r\n").encode())
    return p


def test_parse_both_row_shapes_crlf_and_blank_lines(tmp_path):
    f = write(tmp_path / "labels.csv",
        "a.png;1454538950537;175586236;Ball;384;459;413;433;ball\n"
        "a.png;1454538950537;175586236;HardBall\n"
        "b.png;1454525172651;175586236;NoBall\n"
        "c.png;1;x;Ignore\n"
        "a.png;1;x;Cross;335;57;335;57;cross\n"
        "\n")
    assert parse_label_file(f) == [
        LabelRow(1, "a.png", "Ball", (384, 459, 413, 433)),
        LabelRow(2, "a.png", "HardBall", None),
        LabelRow(3, "b.png", "NoBall", None),
        LabelRow(4, "c.png", "Ignore", None),
        LabelRow(5, "a.png", "Cross", (335, 57, 335, 57)),
    ]


@pytest.mark.parametrize("row", [
    "a.png;1;x;Ball",                      # Ball without coordinates
    "a.png;1;x;NoBall;1;2;3;4;ball",       # NoBall with coordinates
    "a.png;1;x;Foo",                       # unknown class
    "a.png;1;x;Ball;1;2;three;4;ball",     # non-integer coordinate
    "a.png;1;x;Ball;1;2",                  # wrong field count
])
def test_malformed_row_is_error_with_location(tmp_path, row):
    f = write(tmp_path / "labels.csv", "b.png;1;x;NoBall\n" + row + "\n")
    with pytest.raises(PreprocessError, match=r"labels\.csv:2"):
        parse_label_file(f)
