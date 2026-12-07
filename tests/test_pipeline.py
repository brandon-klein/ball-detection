import dataclasses

import numpy as np
import pytest
from helpers import EXPECTED_CSV, png_chunks

from ball_detection.preprocess.common import PreprocessError
from ball_detection.preprocess.pipeline import Summary, build_dataset, format_summary
from ball_detection.preprocess.pngio import load_image


def test_build_dataset_fixture(fixture_tree, tmp_path):
    out = tmp_path / "result"
    summary = build_dataset(fixture_tree, out, clip=False, workers=2)
    assert summary == Summary(images_read=7, skipped_missing_image=1, dropped_multi_ball=1,
                              dropped_unlabeled=1, dropped_duplicate=1, dropped_duplicate_conflict=0,
                              boxes_clipped=None, ball=2, noball=2)
    assert (out / "labels.csv").read_text() == EXPECTED_CSV
    assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()) == [
        "ball/00001.png", "ball/00002.png", "labels.csv", "noball/00003.png", "noball/00004.png"]
    for new, orig in [("ball/00001.png", "SetA/a1.png"), ("ball/00002.png", "SetA/a3.png"),
                      ("noball/00003.png", "false/SetB/Game1/n3.png"), ("noball/00004.png", "false/SetB/n1.png")]:
        assert png_chunks((out / new).read_bytes()) == ["IHDR", "IDAT", "IEND"]
        assert np.array_equal(load_image(out / new), load_image(fixture_tree / orig))


def test_build_dataset_clipped(fixture_tree, tmp_path):
    summary = build_dataset(fixture_tree, tmp_path / "r", clip=True, workers=2)
    assert summary.boxes_clipped == 1
    assert (tmp_path / "r/labels.csv").read_text().splitlines()[2] == "ball/00002.png,true,0,297,60,386"


def test_build_dataset_is_deterministic(fixture_tree, tmp_path):
    build_dataset(fixture_tree, tmp_path / "r1", clip=False, workers=2)
    build_dataset(fixture_tree, tmp_path / "r2", clip=False, workers=1)
    for p in (tmp_path / "r1").rglob("*"):
        if p.is_file():
            assert p.read_bytes() == (tmp_path / "r2" / p.relative_to(tmp_path / "r1")).read_bytes()


def test_empty_box_error_names_image(fixture_tree, tmp_path):
    csv = fixture_tree / "SetA/labels.csv"
    csv.write_bytes(csv.read_bytes().replace(b"384;459;413;433", b"10;10;10;10"))
    with pytest.raises(PreprocessError, match=r"SetA/a1\.png"):
        build_dataset(fixture_tree, tmp_path / "r", clip=False, workers=1)


def test_format_summary():
    s = Summary(7, 1, 1, 1, 1, 0, 1, 2, 2)
    assert format_summary(s) == (
        "images read: 7\n"
        "label rows skipped (image missing): 1\n"
        "dropped (multiple balls): 1\n"
        "dropped (no label): 1\n"
        "dropped (exact duplicate): 1\n"
        "dropped (duplicate with conflicting labels): 0\n"
        "boxes clipped: 1\n"
        "ball: 2\n"
        "noball: 2")
    assert "boxes clipped" not in format_summary(dataclasses.replace(s, boxes_clipped=None))


def test_existing_result_is_error(fixture_tree, tmp_path):
    out = tmp_path / "result"
    out.mkdir()
    with pytest.raises(PreprocessError, match="already exists"):
        build_dataset(fixture_tree, out, clip=False, workers=1)


def test_empty_result_is_an_error(tmp_path):
    extracted = tmp_path / "extracted"
    extracted.mkdir()
    with pytest.raises(PreprocessError, match="no labelled images found in archive"):
        build_dataset(extracted, tmp_path / "result", clip=False, workers=1)
    assert not (tmp_path / "result").exists()


def test_progress_callback(fixture_tree, tmp_path):
    msgs = []
    build_dataset(fixture_tree, tmp_path / "r", clip=False, workers=1, progress=msgs.append)
    assert msgs == ["reading labels", "hashing 5 images", "re-saving 4 images"]
