import numpy as np
import pytest
from helpers import with_text_chunks

from ball_detection.preprocess.common import PreprocessError
from ball_detection.preprocess.dedup import DedupStats, drop_exact_duplicates, hash_images
from ball_detection.preprocess.labels import Sample
from ball_detection.preprocess.pngio import encode_png


def test_hash_ignores_metadata_but_not_pixels(tmp_path):
    a = encode_png(np.full((480, 640, 3), 7, np.uint8))
    (tmp_path / "x.png").write_bytes(with_text_chunks(a, {"pitch": "1"}))
    (tmp_path / "y.png").write_bytes(with_text_chunks(a, {"pitch": "2"}))
    (tmp_path / "z.png").write_bytes(encode_png(np.full((480, 640, 3), 8, np.uint8)))
    h = hash_images(tmp_path, ["x.png", "y.png", "z.png"])
    assert h["x.png"] == h["y.png"] != h["z.png"]


def test_hash_rejects_wrong_shape_and_corrupt(tmp_path):
    (tmp_path / "s.png").write_bytes(encode_png(np.zeros((2, 2, 3), np.uint8)))
    with pytest.raises(PreprocessError, match=r"s\.png"):
        hash_images(tmp_path, ["s.png"])
    (tmp_path / "bad.png").write_bytes(b"junk")
    with pytest.raises(PreprocessError, match=r"bad\.png"):
        hash_images(tmp_path, ["bad.png"])


def test_drop_exact_duplicates_keeps_first_and_drops_conflicts():
    s = [Sample("a", True, (1, 2, 3, 4)), Sample("b", True, (5, 6, 7, 8)),
         Sample("c", False, None), Sample("d", False, None),
         Sample("e", True, (1, 2, 3, 4)), Sample("f", False, None)]
    hashes = {"a": "h1", "b": "h1", "c": "h2", "d": "h2", "e": "h3", "f": "h3"}
    kept, stats = drop_exact_duplicates(s, hashes)
    assert kept == [s[0], s[2]]
    assert stats == DedupStats(dropped_duplicate=2, dropped_duplicate_conflict=2)
