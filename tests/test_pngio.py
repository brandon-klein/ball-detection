import struct

import numpy as np
import pytest
from helpers import png_chunks, with_text_chunks

from ball_detection.preprocess import pngio
from ball_detection.preprocess.common import PreprocessError
from ball_detection.preprocess.pngio import encode_png, load_image, resave_image


def test_encode_roundtrip_minimal_and_deterministic(tmp_path):
    img = np.random.default_rng(0).integers(0, 256, (480, 640, 3), dtype=np.uint8)
    data = encode_png(img)
    assert png_chunks(data) == ["IHDR", "IDAT", "IEND"]
    assert struct.unpack(">IIBBBBB", data[16:29]) == (640, 480, 8, 2, 0, 0, 0)
    assert encode_png(img) == data
    (tmp_path / "x.png").write_bytes(data)
    assert np.array_equal(load_image(tmp_path / "x.png"), img)


def test_resave_strips_metadata_and_keeps_pixels(tmp_path):
    img = np.random.default_rng(1).integers(0, 256, (480, 640, 3), dtype=np.uint8)
    src = tmp_path / "src.png"
    src.write_bytes(with_text_chunks(encode_png(img), {"pitch": "0.22", "roll": "-0.09"}))
    assert png_chunks(src.read_bytes()) == ["IHDR", "tEXt", "tEXt", "IDAT", "IEND"]
    resave_image(src, tmp_path / "dst.png")
    assert png_chunks((tmp_path / "dst.png").read_bytes()) == ["IHDR", "IDAT", "IEND"]
    assert np.array_equal(load_image(tmp_path / "dst.png"), load_image(src))


def test_resave_rejects_wrong_shape(tmp_path):
    (tmp_path / "s.png").write_bytes(encode_png(np.zeros((2, 2, 3), np.uint8)))
    with pytest.raises(PreprocessError, match=r"s\.png.*\(2, 2, 3\)"):
        resave_image(tmp_path / "s.png", tmp_path / "d.png")


def test_resave_detects_mismatch(tmp_path, monkeypatch):
    img = np.zeros((480, 640, 3), np.uint8)
    (tmp_path / "s.png").write_bytes(encode_png(img))
    real = pngio.encode_png
    monkeypatch.setattr(pngio, "encode_png", lambda a: real(a + 1))
    with pytest.raises(PreprocessError, match="differs"):
        pngio.resave_image(tmp_path / "s.png", tmp_path / "d.png")


def test_load_corrupt_file_is_preprocess_error(tmp_path):
    (tmp_path / "bad.png").write_bytes(b"not a png")
    with pytest.raises(PreprocessError, match=r"bad\.png"):
        load_image(tmp_path / "bad.png")
