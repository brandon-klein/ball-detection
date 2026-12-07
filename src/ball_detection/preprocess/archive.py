import shutil
import subprocess
from pathlib import Path

from ball_detection.preprocess.common import PreprocessError


def extract_archive(archive: Path, dest: Path) -> None:
    if shutil.which("bsdtar") is None:
        raise PreprocessError("bsdtar not found (it ships with macOS)")
    dest.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        ["bsdtar", "-xf", str(archive), "-C", str(dest)],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        tail = proc.stderr.strip()[-500:]
        raise PreprocessError(f"bsdtar failed ({proc.returncode}): {tail}")
