import pytest

from ball_detection.preprocess.common import PreprocessError
from ball_detection.preprocess.labels import (
    LabelRow, LabelStats, Sample, collect_samples, parse_label_file,
)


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


def test_collect_samples_fixture(fixture_tree):
    samples, stats = collect_samples(fixture_tree)
    assert samples == [
        Sample("SetA/a1.png", True, (384, 459, 413, 433)),
        Sample("SetA/a3.png", True, (59, 333, -27, 350)),
        Sample("false/SetB/Game1/n3.png", False, None),
        Sample("false/SetB/n1.png", False, None),
        Sample("false/SetB/n2.png", False, None),
    ]
    assert stats == LabelStats(images_read=7, skipped_missing_image=1,
                               dropped_multi_ball=1, dropped_unlabeled=1)


def test_ball_row_under_false_is_error(fixture_tree):
    (fixture_tree / "false/SetB/labels.csv").write_bytes(b"n1.png;1;x;Ball;1;2;3;4;ball\r\n")
    with pytest.raises(PreprocessError, match="false/"):
        collect_samples(fixture_tree)


def test_noball_row_outside_false_is_error(fixture_tree):
    (fixture_tree / "SetA/labels.csv").write_bytes(b"a1.png;1;x;NoBall\r\n")
    with pytest.raises(PreprocessError, match="NoBall"):
        collect_samples(fixture_tree)


def test_duplicate_filename_in_archive_is_error(fixture_tree):
    (fixture_tree / "false/SetB/Game1/n1.png").write_bytes((fixture_tree / "false/SetB/n1.png").read_bytes())
    with pytest.raises(PreprocessError, match="n1.png"):
        collect_samples(fixture_tree)


def test_image_in_two_label_files_is_error(fixture_tree):
    (fixture_tree / "false/SetB/Game1/labels.csv").write_bytes(b"n3.png;1;x;NoBall\r\n")
    with pytest.raises(PreprocessError, match="more than one labels.csv"):
        collect_samples(fixture_tree)


def test_image_outside_csv_subtree_counts_as_missing(fixture_tree):
    (fixture_tree / "false/SetC").mkdir()
    (fixture_tree / "false/SetC/labels.csv").write_bytes(b"n1.png;1;x;NoBall\r\n")
    _, stats = collect_samples(fixture_tree)
    assert stats.skipped_missing_image == 2
