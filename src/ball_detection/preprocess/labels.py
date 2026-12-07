"""Parsing of the archive's semicolon-separated labels.csv."""

from dataclasses import dataclass
from pathlib import Path

from .common import PreprocessError

_BOX_CLASSES = {"Ball", "Cross"}
_PLAIN_CLASSES = {"NoBall", "HardBall", "Ignore"}


@dataclass(frozen=True)
class LabelRow:
    line: int
    filename: str
    cls: str
    points: tuple[int, int, int, int] | None


def parse_label_file(path: Path) -> list[LabelRow]:
    try:
        text = path.read_text(encoding="utf-8")
    except UnicodeDecodeError as e:
        raise PreprocessError(f"{path}: not valid UTF-8: {e}") from e

    rows = []
    for line, raw in enumerate(text.splitlines(), start=1):
        if not raw.strip():
            continue
        rows.append(_parse_row(path, line, raw))
    return rows


def _parse_row(path: Path, line: int, raw: str) -> LabelRow:
    fields = raw.split(";")
    try:
        if len(fields) == 9 and fields[3] in _BOX_CLASSES:
            points = tuple(int(v) for v in fields[4:8])
            return LabelRow(line, fields[0], fields[3], points)
        if len(fields) == 4 and fields[3] in _PLAIN_CLASSES:
            return LabelRow(line, fields[0], fields[3], None)
    except ValueError:
        pass
    raise PreprocessError(f"{path}:{line}: malformed row: {raw!r}")


@dataclass(frozen=True)
class Sample:
    original: str  # POSIX path relative to the extracted root
    ball: bool
    diameter: tuple[int, int, int, int] | None  # set iff ball


@dataclass(frozen=True)
class LabelStats:
    images_read: int
    skipped_missing_image: int
    dropped_multi_ball: int
    dropped_unlabeled: int


def collect_samples(root: Path) -> tuple[list[Sample], LabelStats]:
    images = _index_images(root)

    # image path -> (labels.csv path, Ball/NoBall rows for that image)
    rows_by_image: dict[str, tuple[Path, list[LabelRow]]] = {}
    skipped_missing = 0
    for csv_path in sorted(root.rglob("labels.csv")):
        csv_dir = csv_path.parent.relative_to(root)
        for row in parse_label_file(csv_path):
            if row.cls not in ("Ball", "NoBall"):
                continue
            image = images.get(row.filename)
            if image is None or not image.is_relative_to(csv_dir):
                skipped_missing += 1
                continue
            if image.parts[0] == "false":
                if row.cls == "Ball":
                    raise PreprocessError(
                        f"{csv_path}:{row.line}: Ball row for image under false/: {image.as_posix()}")
            elif row.cls == "NoBall":
                raise PreprocessError(
                    f"{csv_path}:{row.line}: NoBall row for image outside false/: {image.as_posix()}")
            key = image.as_posix()
            owner, rows = rows_by_image.setdefault(key, (csv_path, []))
            if owner != csv_path:
                raise PreprocessError(
                    f"{key}: listed in more than one labels.csv: {owner} and {csv_path}")
            rows.append(row)

    samples = []
    multi_ball = 0
    for original in sorted(rows_by_image):
        _, rows = rows_by_image[original]
        balls = [r for r in rows if r.cls == "Ball"]
        if len(balls) > 1:
            multi_ball += 1
        elif balls:
            samples.append(Sample(original, True, balls[0].points))
        else:
            samples.append(Sample(original, False, None))

    stats = LabelStats(
        images_read=len(images),
        skipped_missing_image=skipped_missing,
        dropped_multi_ball=multi_ball,
        dropped_unlabeled=len(images) - len(rows_by_image),
    )
    return sorted(samples, key=lambda s: s.original), stats


def _index_images(root: Path) -> dict[str, Path]:
    images: dict[str, Path] = {}
    for path in sorted(root.rglob("*.png")):
        rel = path.relative_to(root)
        if path.name in images:
            raise PreprocessError(
                f"duplicate image filename {path.name}: {images[path.name].as_posix()} and {rel.as_posix()}")
        images[path.name] = rel
    return images
