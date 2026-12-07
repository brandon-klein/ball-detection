import argparse
import shutil
import sys
from collections.abc import Sequence
from pathlib import Path

from ball_detection.preprocess.archive import extract_archive
from ball_detection.preprocess.common import PreprocessError
from ball_detection.preprocess.pipeline import build_dataset, format_summary

DEFAULT_ARCHIVE = Path("data/images+labels2016.rar")
STAGING_NAME = ".preprocess-tmp"
OUTPUT_NAMES = ("ball", "noball", "labels.csv")


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="preprocess",
        description="Convert the ball-detection archive into ball/ and noball/ PNG folders plus labels.csv.",
    )
    parser.add_argument("archive", nargs="?", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--out", type=Path, default=None, help="output folder (default: the archive's folder)")
    parser.add_argument("--clip-boxes", action="store_true", help="clip boxes to the image bounds")
    parser.add_argument("--force", action="store_true", help="replace existing outputs")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    archive: Path = args.archive
    if not archive.is_file():
        print(f"error: archive not found: {archive}", file=sys.stderr)
        return 1

    out: Path = args.out or archive.parent
    try:
        out.mkdir(parents=True, exist_ok=True)
        existing = [n for n in OUTPUT_NAMES if (out / n).exists()]
        if existing and not args.force:
            print(
                f"error: {', '.join(existing)} already exist in {out}; use --force to replace",
                file=sys.stderr,
            )
            return 1
        staging = out / STAGING_NAME
        shutil.rmtree(staging, ignore_errors=True)
        staging.mkdir()
    except OSError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    try:
        extract_archive(archive, staging / "extracted")
        summary = build_dataset(staging / "extracted", staging / "result", args.clip_boxes)
        for name in existing:
            target = out / name
            if target.is_dir():
                shutil.rmtree(target)
            else:
                target.unlink()
        for name in OUTPUT_NAMES:
            (staging / "result" / name).rename(out / name)
        print(format_summary(summary))
        return 0
    except (PreprocessError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    finally:
        shutil.rmtree(staging, ignore_errors=True)
