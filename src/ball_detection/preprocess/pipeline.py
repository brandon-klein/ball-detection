import csv
from collections.abc import Callable, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from ball_detection.preprocess.boxes import diameter_to_box
from ball_detection.preprocess.common import PreprocessError
from ball_detection.preprocess.dedup import drop_exact_duplicates, hash_images
from ball_detection.preprocess.labels import collect_samples
from ball_detection.preprocess.pngio import resave_image

Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class Summary:
    images_read: int
    skipped_missing_image: int
    dropped_multi_ball: int
    dropped_unlabeled: int
    dropped_duplicate: int
    dropped_duplicate_conflict: int
    boxes_clipped: int | None
    ball: int
    noball: int


def write_labels_csv(path: Path, rows: Sequence[tuple[str, bool, Box | None]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["img", "ball", "x1", "y1", "x2", "y2"])
        for img, ball, box in rows:
            coords = [""] * 4 if box is None else list(box)
            writer.writerow([img, "true" if ball else "false", *coords])


def build_dataset(
    extracted: Path,
    result: Path,
    clip: bool,
    workers: int | None = None,
    progress: Callable[[str], None] | None = None,
) -> Summary:
    def report(msg: str) -> None:
        if progress is not None:
            progress(msg)

    if result.exists():
        raise PreprocessError(f"output folder already exists: {result}")
    report("reading labels")
    samples, label_stats = collect_samples(extracted)
    report(f"hashing {len(samples)} images")
    hashes = hash_images(extracted, [s.original for s in samples])
    kept, dedup_stats = drop_exact_duplicates(samples, hashes)
    if not kept:
        raise PreprocessError("no labelled images found in archive")

    jobs: list[tuple[Path, Path]] = []
    rows: list[tuple[str, bool, Box | None]] = []
    clipped = 0
    for i, sample in enumerate(kept, start=1):
        folder = "ball" if sample.ball else "noball"
        rel = f"{folder}/{i:05d}.png"
        box = None
        if sample.ball:
            assert sample.diameter is not None
            try:
                box = diameter_to_box(sample.diameter, clip)
                if clip and box != diameter_to_box(sample.diameter, False):
                    clipped += 1
            except PreprocessError as e:
                raise PreprocessError(f"{sample.original}: {e}") from e
        jobs.append((extracted / sample.original, result / rel))
        rows.append((rel, sample.ball, box))

    report(f"re-saving {len(jobs)} images")
    result.mkdir(parents=True)
    (result / "ball").mkdir()
    (result / "noball").mkdir()
    if jobs:
        srcs, dsts = zip(*jobs)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for _ in pool.map(resave_image, srcs, dsts, chunksize=64):
                pass
    write_labels_csv(result / "labels.csv", rows)

    n_ball = sum(1 for _, ball, _ in rows if ball)
    return Summary(
        images_read=label_stats.images_read,
        skipped_missing_image=label_stats.skipped_missing_image,
        dropped_multi_ball=label_stats.dropped_multi_ball,
        dropped_unlabeled=label_stats.dropped_unlabeled,
        dropped_duplicate=dedup_stats.dropped_duplicate,
        dropped_duplicate_conflict=dedup_stats.dropped_duplicate_conflict,
        boxes_clipped=clipped if clip else None,
        ball=n_ball,
        noball=len(rows) - n_ball,
    )


def format_summary(summary: Summary) -> str:
    lines = [
        f"images read: {summary.images_read}",
        f"label rows skipped (image missing): {summary.skipped_missing_image}",
        f"dropped (multiple balls): {summary.dropped_multi_ball}",
        f"dropped (no label): {summary.dropped_unlabeled}",
        f"dropped (exact duplicate): {summary.dropped_duplicate}",
        f"dropped (duplicate with conflicting labels): {summary.dropped_duplicate_conflict}",
    ]
    if summary.boxes_clipped is not None:
        lines.append(f"boxes clipped: {summary.boxes_clipped}")
    lines += [f"ball: {summary.ball}", f"noball: {summary.noball}"]
    return "\n".join(lines)
