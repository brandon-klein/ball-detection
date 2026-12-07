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
