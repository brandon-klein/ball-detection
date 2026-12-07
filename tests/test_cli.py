import zipfile
from pathlib import Path

import pytest
from helpers import EXPECTED_CSV

from ball_detection.preprocess import archive, cli
from ball_detection.preprocess.cli import main
from ball_detection.preprocess.common import PreprocessError


@pytest.fixture
def archive_zip(fixture_tree, tmp_path):
    path = tmp_path / "src" / "archive.zip"
    path.parent.mkdir()
    with zipfile.ZipFile(path, "w") as zf:
        for p in sorted(fixture_tree.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(fixture_tree).as_posix())
    return path


def run(*args):
    return main([str(a) for a in args])


def test_end_to_end(archive_zip, tmp_path, capsys):
    out = tmp_path / "out"
    before = archive_zip.read_bytes()
    assert run(archive_zip, "--out", out) == 0
    assert (out / "labels.csv").read_text() == EXPECTED_CSV
    assert not (out / ".preprocess-tmp").exists()
    assert archive_zip.read_bytes() == before
    assert "dropped (multiple balls): 1" in capsys.readouterr().out


def test_default_out_is_archive_folder(archive_zip):
    assert run(archive_zip) == 0
    assert (archive_zip.parent / "labels.csv").exists()


def test_existing_outputs_refused_without_force(archive_zip, tmp_path, capsys):
    out = tmp_path / "out"
    out.mkdir()
    (out / "labels.csv").write_text("old")
    assert run(archive_zip, "--out", out) == 1
    err = capsys.readouterr().err
    assert "labels.csv" in err and "--force" in err
    assert (out / "labels.csv").read_text() == "old" and not (out / "ball").exists()
    assert run(archive_zip, "--out", out, "--force") == 0
    assert (out / "labels.csv").read_text() == EXPECTED_CSV


def test_leftover_staging_is_removed(archive_zip, tmp_path):
    out = tmp_path / "out"
    (out / ".preprocess-tmp/junk").mkdir(parents=True)
    assert run(archive_zip, "--out", out) == 0
    assert not (out / ".preprocess-tmp").exists()


def test_missing_archive_creates_nothing(tmp_path, capsys):
    assert run(tmp_path / "nope.rar", "--out", tmp_path / "out") == 1
    assert "archive not found" in capsys.readouterr().err
    assert not (tmp_path / "out").exists()


def test_missing_bsdtar(archive_zip, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(archive.shutil, "which", lambda name: None)
    assert run(archive_zip, "--out", tmp_path / "out") == 1
    assert "bsdtar" in capsys.readouterr().err
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == []


def test_failure_keeps_previous_outputs(archive_zip, tmp_path, monkeypatch):
    out = tmp_path / "out"
    assert run(archive_zip, "--out", out) == 0

    def boom(*a, **k):
        raise PreprocessError("bad label")

    monkeypatch.setattr(cli, "build_dataset", boom)
    assert run(archive_zip, "--out", out, "--force") == 1
    assert (out / "labels.csv").read_text() == EXPECTED_CSV
    assert not (out / ".preprocess-tmp").exists()


def test_interrupt_cleans_staging(archive_zip, tmp_path, monkeypatch):
    def interrupt(*a, **k):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "build_dataset", interrupt)
    with pytest.raises(KeyboardInterrupt):
        run(archive_zip, "--out", tmp_path / "out")
    assert not (tmp_path / "out/.preprocess-tmp").exists()


def test_clip_flag(archive_zip, tmp_path):
    assert run(archive_zip, "--out", tmp_path / "o", "--clip-boxes") == 0
    assert "ball/00002.png,true,0,297,60,386" in (tmp_path / "o/labels.csv").read_text()


def test_failed_swap_restores_previous_outputs(archive_zip, tmp_path, monkeypatch, capsys):
    out = tmp_path / "out"
    assert run(archive_zip, "--out", out) == 0
    (out / "ball" / "marker.txt").write_text("keep")
    (out / "labels.csv").write_text("old")

    real_rename = Path.rename

    def flaky(self, target):
        if self.name == "labels.csv" and self.parent.name == "result":
            raise OSError("disk on fire")
        return real_rename(self, target)

    monkeypatch.setattr(Path, "rename", flaky)
    assert run(archive_zip, "--out", out, "--force") == 1
    assert "disk on fire" in capsys.readouterr().err
    assert (out / "labels.csv").read_text() == "old"
    assert (out / "ball" / "marker.txt").read_text() == "keep"
    assert (out / "noball").is_dir()
    assert not (out / ".preprocess-tmp").exists()
