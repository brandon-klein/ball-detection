import subprocess
from pathlib import Path

import numpy as np
import pytest
from helpers import png_chunks

from ball_detection.preprocess.cli import main
from ball_detection.preprocess.pngio import load_image

ARCHIVE = Path(__file__).parents[1] / "data/images+labels2016.rar"


@pytest.mark.realdata
@pytest.mark.skipif(not ARCHIVE.exists(), reason="archive not present")
def test_real_archive(tmp_path, capsys):
    out = tmp_path / "out"
    assert main([str(ARCHIVE), "--out", str(out)]) == 0
    text = capsys.readouterr().out
    for line in ["images read: 28914", "label rows skipped (image missing): 0",
                 "dropped (multiple balls): 543", "dropped (no label): 0",
                 "dropped (exact duplicate): 0", "ball: 2622", "noball: 25749"]:
        assert line in text.splitlines()
    rows = (out / "labels.csv").read_text().splitlines()
    assert len(rows) == 1 + 28371
    assert rows[1] == "ball/00001.png,true,200,109,281,191"
    assert rows[2515] == "ball/02515.png,true,-28,297,60,386"
    assert rows[2622] == "ball/02622.png,true,33,294,177,439"
    assert rows[2623] == "noball/02623.png,false,,,,"
    assert rows[-1] == "noball/28371.png,false,,,,"
    assert len(list((out / "ball").iterdir())) == 2622
    assert len(list((out / "noball").iterdir())) == 25749
    for p in sorted((out / "noball").iterdir())[::2500] + sorted((out / "ball").iterdir())[::300]:
        assert png_chunks(p.read_bytes()) == ["IHDR", "IDAT", "IEND"]
        assert load_image(p).shape == (480, 640, 3)
    pairs = {
        "ball/00001.png": "2016BerlinIntensivA/LowerGame2/2016BerlinIntensivG2A_Day2_00017292_L.png",
        "ball/02515.png": "RoHOW2015C/RoHOW2015SoftFoamG1G_SoftFoamTests_00979969_U.png",
        "noball/28371.png": "false/china2015/ChinaTest2015GAC1G_AnyCarpet_00092358_L.png",
    }
    orig = tmp_path / "orig"
    orig.mkdir()
    subprocess.run(["bsdtar", "-xf", str(ARCHIVE), "-C", str(orig), *pairs.values()], check=True)
    for new, member in pairs.items():
        assert np.array_equal(load_image(out / new), load_image(orig / member))
