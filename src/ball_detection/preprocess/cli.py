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


def _swap_in(result: Path, old: Path, out: Path, existing: Sequence[str]) -> None:
    """Move existing outputs aside, then move the new ones in; undo everything on failure."""
    old.mkdir()
    moved_old: list[str] = []
    placed: list[str] = []
    try:
        for name in existing:
            (out / name).rename(old / name)
            moved_old.append(name)
        for name in OUTPUT_NAMES:
            (result / name).rename(out / name)
            placed.append(name)
    except BaseException:
        for name in placed:
            (out / name).rename(result / name)
        for name in moved_old:
            (old / name).rename(out / name)
        raise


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

    def log(msg: str) -> None:
        print(msg, file=sys.stderr)

    try:
        log("extracting archive")
        extract_archive(archive, staging / "extracted")
        summary = build_dataset(staging / "extracted", staging / "result", args.clip_boxes, progress=log)
        print(format_summary(summary))
        log("replacing outputs")
        _swap_in(staging / "result", staging / "old", out, existing)
        return 0
    except (PreprocessError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("error: interrupted", file=sys.stderr)
        return 130
    except Exception as e:
        print(f"error: unexpected {type(e).__name__}: {e}", file=sys.stderr)
        return 1
    finally:
        shutil.rmtree(staging, ignore_errors=True)
