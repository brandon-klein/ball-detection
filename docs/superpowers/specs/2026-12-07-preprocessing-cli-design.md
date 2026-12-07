# Preprocessing CLI — Design

Date: 2026-12-07
Status: approved (revision 2, output folders ball/ and noball/)
Source spec: `~/Documents/Studium/Maschinelles Lernen in der Robotik/Preprocessing.md`

## Intent

This is a course project for "Maschinelles Lernen in der Robotik". The goal is to
train a model that looks at one 640×480 NAO robot camera image, says whether a
ball is visible, and predicts **one bounding box**. The raw data comes as one RAR
archive whose label files are scattered and inconsistent. This tool turns it into
a flat, clean dataset: two image folders and one `labels.csv`, which a training
script can read directly.

The course document lists five steps: unpack, merge CSVs, re-save via mlx-data,
remove duplicates by hash, and rename/move. Only the **end result** of those
steps matters, so the tool doesn't have to follow them literally.

The re-save step exists so that each image file holds **only the data mlx-data
actually reads**. Metadata gets stripped, and loading the new file gives exactly
the same array as loading the original.

## What the source data actually looks like

These findings come from unpacking and inspecting the full archive
(`data/images+labels2016.rar`, 14.4 GB):

- **Images.**
  - 28,914 PNGs, all 640×480, 8-bit RGB, non-interlaced.
  - They're stored uncompressed in the RAR, so unpacking takes about 13 s.
  - Every one loads with mlx-data `load_image` as a `480×640×3 uint8` array.
  - Filenames are unique across the whole archive.
- **Metadata.** Every PNG has exactly the chunks `IHDR`, `tEXt`×2, `IDAT`,
  `IEND`. The two text entries are `pitch` and `roll`, the camera orientation at
  capture time. mlx-data ignores them.
- **Layout.**
  - There are 14 top-level "ball" folders, some with `Game*`/`*Game*`
    subfolders, plus a `false/` tree of no-ball folders.
  - Each folder has a `labels.csv`.
  - There are also extra label files: `labels.csv.backup`, `labels - Kopie.csv`
    (which differs from `labels.csv`) and `labelsSubfolders.csv` (which uses
    Windows absolute paths).
- **CSV format.** Fields are separated by semicolons. There's no header, and
  lines end in CRLF.
  - Rows with 9 fields: `file;timestamp;labeler;Class;x1;y1;x2;y2;class`, where
    Class is `Ball` or `Cross`.
  - Rows with 4 fields: `file;timestamp;labeler;Class`, where Class is `NoBall`,
    `HardBall` or `Ignore`.
  - One image can have several rows: one per ball, plus flags.
- **Coordinates are not box corners.**
  - `(x1,y1)` and `(x2,y2)` are the two ends of the ball's **diameter**. Usually
    that's bottom then top, but the order varies. This was checked visually.
  - Balls that are partly out of frame have points outside the image. Of the
    2,622 single-ball images, 497 have a box (built from the diameter) that
    reaches past the image edge, by up to 115 px.
- **Classes.**
  - `Ball`: 3,951 rows.
  - `HardBall`: 523. This flags a "hard example" on images that also have `Ball`
    rows.
  - `NoBall`: 25,749, all in `false/`.
  - `Ignore`: 291, and `Cross`: 196 (penalty-mark labels in RoHOW2015).
  - None of the images referenced only by `Ignore` rows are in the archive.
    Neither are the 2 images referenced only by `Cross`.
- **Path quirk.** `false/NaoLab2016Balls/labels.csv` lists files that live in its
  `Game1/` and `Game2/` subfolders.
- **Multiple balls.** 543 ball images have 2–4 `Ball` rows; 528 of them come from
  the staged `2016NaoLab5BallsUpper` session. 2,622 have exactly one.
- **Duplicates.**
  - No two images are byte-identical or identical after loading with mlx-data.
  - There are near-identical images: the 103 RoHOW2015B/C re-encodes and about 50
    consecutive frames from a stationary robot. These are **kept** by decision.
- **mlx-data 0.2.0 cannot write PNG.** `Buffer.save_image` always writes lossy
  JPEG and forces a `.jpg` extension, whatever filename it's given. That makes it
  unusable for the re-save.
- **Lossless re-save works.** A PNG written by our own code (stdlib `zlib` +
  numpy, only `IHDR`/`IDAT`/`IEND`) loads back in mlx-data as exactly the same
  array as the original. This held for 60 of 60 sampled images.
  - With the PNG "Sub" filter and zlib level 6, files average about 357 KB
    (originals: 473 KB). That's about 60 ms per image including two decodes, or
    roughly 2–3 min for everything on 14 cores.
  - PPM/BMP are also exact but about 900 KB each (double the disk).

## Goals

- One command turns the archive into the layout and `labels.csv` below.
- Exactly one box per image in `ball/`, correctly converted from the diameter
  labels. Clipping to the image is optional.
- Every output image is a re-saved file containing only pixel data. Loading it
  with mlx-data gives **exactly** the array that loading the original gives, and
  this is checked for every image.
- No two output images are identical after loading with mlx-data.
- Deterministic: the same archive and flags produce a byte-identical
  `labels.csv`, the same file names and byte-identical image files.

## Non-goals

- Train/validation/test splits, augmentation, resizing, colour conversion.
- Removing near-duplicates. Only exact duplicates are removed.
- Keeping the `HardBall` flag, `Cross` labels, labeler, timestamp, or the
  `pitch`/`roll` metadata.
- Keeping a mapping from new names back to original filenames.
- Supporting archives other than this one, or platforms without `bsdtar`.

## Anti-goals (failure even if it "works")

- A `labels.csv` row for a ball image whose box is wrong, missing, or belongs to a different ball.
- A ball image filed under `noball/`, or the reverse.
- Silently dropping or mishandling data. Every drop must be counted in the
  printed summary, and anything unexpected must stop the run with an error.
- An output image whose mlx-data array differs from the original's in any
  value. That rules out lossy formats such as mlx-data's own `save_image`.
- Leaving `data/` half-converted after a failure.
- Modifying or deleting the `.rar`.

## Constraints

- Python ≥ 3.13, managed with `uv`.
- The existing dependency is `mlx-data>=0.2.0`, which brings numpy. Avoid new
  runtime dependencies; PNG writing uses stdlib `zlib`.
- macOS on Apple Silicon. `bsdtar` (libarchive 3.7, shipped with macOS) extracts
  this RAR correctly, including the compressed CSVs. This was verified.
- Disk: worst case about 28 GB free on the output volume during a run (extracted
  originals plus re-saved copies in staging). About 190 GB is free today.

## Approaches considered

| | Approach | Trade-off |
|-|-|-|
| **A (picked)** | One command rebuilds everything from the archive into a staging folder, then swaps the result into place. | Simple, deterministic and atomic. There's no intermediate state to inspect, and any rule change means a full rebuild (a few minutes). |
| B | One subcommand per course step (`extract`, `merge-labels`, `check`, `dedup`, `organize`), each changing `data/` in place. | Mirrors the course document and lets you inspect the data between steps. But each step depends on whatever the previous one left behind, so an interrupted or repeated run can leave `data/` inconsistent. It's also more code. |
| — (dropped) | Pure Python that reads the RAR without unpacking it. | No installed library can do this, and `rarfile` still needs an external tool for the compressed CSVs. |

The user picked **A**.

Re-save format options:

- **PNG written by the tool (picked).** It keeps the `.png` suffix from the
  course document, makes files smaller than the originals, adds no dependency,
  and is lossless.
- mlx-data `save_image`: rejected because it is lossy JPEG.
- PPM/BMP: rejected because they're twice the size and the speed gain doesn't
  matter.
- Pillow: rejected because it's a new dependency that the stdlib makes
  unnecessary.

## Decisions

Decided by the user:

- Output has **one box per image**.
- Images with **two or more balls are dropped** entirely.
- One single command (approach A).
- Box clipping is **optional, controlled by a CLI flag**.
- Images are **re-saved** so that each file holds only what mlx-data reads. The
  format doesn't have to be PNG, as long as loading the new file gives the same
  array as loading the original.
- **Only exact duplicates** are removed: images whose mlx-data arrays are
  identical.
- Output folders are named **`ball/` and `noball/`**.

Claude's calls (the user didn't object):

- The re-save format is a **minimal PNG written by the tool**. See above.
- Files are **numbered sequentially** in sorted order of their original archive
  path.
- From each duplicate group, the image whose original path sorts first is kept.
- `Ignore`, `Cross`, `HardBall` and backup/copy CSVs are dropped.
- Boxes are **not clipped by default**. Clipping is turned on with
  `--clip-boxes`.

## Output contract

```
<out>/                         # default: the archive's folder, i.e. data/
├─ ball/
│  └─ 00001.png …
├─ noball/
│  └─ 02623.png …
├─ images+labels2016.rar       # untouched
└─ labels.csv
```

**Images.**
- Each is a PNG with only `IHDR`, `IDAT` and `IEND` chunks: 8-bit RGB,
  640×480, non-interlaced.
- Loading it with mlx-data gives exactly the array that loading the original
  gives.

**`labels.csv`.**
- UTF-8, comma-separated, LF line endings, with a header row.
- One row per output image, sorted by file number.

```
img,ball,x1,y1,x2,y2
ball/00001.png,true,212,87,251,126
ball/00002.png,true,-27,301,59,387
noball/02623.png,false,,,,
```

- `img`: path relative to `<out>`, with forward slashes.
- `ball`: `true` or `false`.
- `x1,y1,x2,y2` when `ball` is `true`: integers (inclusive pixel coordinates) with
  `x1 < x2` and `y1 < y2`.
  - Without `--clip-boxes`, the full square around the ball, which may be
    negative or beyond 639/479.
  - With `--clip-boxes`, the square limited to `0..639` × `0..479`.
- `x1,y1,x2,y2` when `ball` is `false`: empty.
- **Numbers.** Five digits, zero-padded, one sequence across both folders. They
  are assigned to the surviving images in sorted order of original archive path.
  Ball images come first today, but that's a side effect, not a rule.

Expected result for this archive: **2,622 in `ball/` + 25,749 in `noball/` =
28,371 images**. No duplicates are removed today.

## Processing rules

1. **Label files.** Read only files named exactly `labels.csv`. A row's image is
   looked up by filename within the CSV's folder and its subfolders.
2. **Row handling.**
   - `Ball` → a ball label (diameter endpoints).
   - `NoBall` → a no-ball label.
   - `HardBall`, `Ignore`, `Cross` → ignored.
   - A row whose image is not in the archive → skipped and counted.
3. **Per image.**
   - Exactly one `Ball` row → ball image (`ball/`).
   - Two or more `Ball` rows → dropped and counted.
   - A `NoBall` row and no `Ball` row → no-ball image (`noball/`).
   - No `Ball` or `NoBall` row → dropped and counted (none today).
4. **Hard errors.** Any of these stops the run:
   - a `Ball` row under `false/`, or a `NoBall` row outside `false/`;
   - a malformed row;
   - a duplicate filename in the archive;
   - an image that doesn't load as `480×640×3 uint8`;
   - an image listed by more than one `labels.csv` (none today);
   - with `--clip-boxes`, a box that is empty after clipping, i.e. `x1 ≥ x2` or
     `y1 ≥ y2` (none today);
   - a re-saved image whose mlx-data array differs from the original's.
5. **Box conversion.** From diameter endpoints `(a,b)` and `(c,d)`:
   - `cx=(a+c)/2`, `cy=(b+d)/2`, `r=√((c−a)²+(d−b)²)/2`;
   - `x1=⌊cx−r⌋`, `y1=⌊cy−r⌋`, `x2=⌈cx+r⌉`, `y2=⌈cy+r⌉`.
   - With `--clip-boxes`, additionally apply `x1=max(0,x1)`, `y1=max(0,y1)`,
     `x2=min(639,x2)`, `y2=min(479,y2)`.
6. **Exact duplicates.** Applies to the images kept after step 3.
   - Hash each image's mlx-data array (e.g. SHA-256 of the raw bytes) and group
     identical hashes.
   - Keep the image whose original path sorts first and drop the rest, counting
     them.
   - If a group mixes ball and no-ball images, drop the whole group and
     count it.
   - Expected today: no groups, nothing removed.
7. **Re-save.** For each surviving image:
   - Write a new PNG from its mlx-data array under its numbered name, containing
     only `IHDR`/`IDAT`/`IEND`.
   - Load the new file with mlx-data and compare it to the original's array;
     any difference is a hard error (rule 4).
   - The original file is not carried into the output.
8. **Numbering and output.** As in the output contract.

## CLI

```
uv run preprocess [ARCHIVE] [--out DIR] [--clip-boxes] [--force]
```

- `ARCHIVE`: default `data/images+labels2016.rar`.
- `--out`: default is the archive's folder.
- `--clip-boxes`: clip ball boxes to the image (rule 5). Off by default.
- If `ball/`, `noball/` or `labels.csv` already exist in `--out`, the
  run stops with an error and changes nothing. `--force` overrides this.
- **Staging.**
  - Work happens in `<out>/.preprocess-tmp/`. That's on the same volume, so
    finished files are moved by renaming.
  - A staging folder left over from a killed run is deleted at the start of the
    next run (Claude's call).
  - Only after everything has succeeded does the tool remove the old outputs
    (with `--force`) and rename the new ones into place.
- **On any failure** (including a missing `bsdtar`): delete the staging folder,
  leave existing outputs and the archive untouched, and exit non-zero with a
  clear message.
- **On success**, print a summary:
  - images read;
  - drops by reason (multi-ball, unlabeled, missing image, duplicate);
  - boxes clipped (only with `--clip-boxes`);
  - final counts per class.

## Packaging and repo hygiene

- Add a build backend and `[project.scripts] preprocess = …` to
  `pyproject.toml` so that `uv run preprocess` works.
- Declare `numpy` explicitly, since the code imports it.
- Add `pytest` as a dev dependency.
- Add a `.gitignore` covering `data/`, `.venv/` and `.DS_Store`, so the 14 GB
  archive and the output can't be committed by accident.

## Testing

- **Unit tests** cover:
  - CSV parsing (both row shapes, CRLF);
  - image lookup in subfolders;
  - the per-image class rules;
  - box conversion, with and without clipping, including reversed endpoint
    order and balls partly out of frame;
  - exact-duplicate grouping and the rule for which image is kept;
  - the PNG writer: output loads back identically in mlx-data and contains no
    chunks other than `IHDR`/`IDAT`/`IEND`;
  - numbering and the `labels.csv` writer.
- **End-to-end test.**
  - It uses a small fixture tree that mimics the extracted archive, with
    synthetic PNGs that carry `tEXt` chunks.
  - The fixture includes one exact-duplicate pair.
  - The core pipeline must therefore accept an already-extracted folder.
    Extraction stays a thin `bsdtar` wrapper.
- **Opt-in real-data test.** It's skipped when the archive is absent. It runs
  the full command and asserts the expected counts above, plus the
  identical-reload check on a sample.

## Left to the builder

- Module layout, the CLI library (stdlib `argparse` is enough) and internal data
  structures.
- PNG encoder details: the row filter (Sub gave about 25% smaller files than no
  filter) and the zlib level, as long as the output is deterministic and loads
  back identically.
- Parallelism for decode/hash/encode. In exploration, an mlx-data stream with
  prefetch decoded all 28,914 images in about 25 s. Encoding should use all
  cores; `zlib` releases the GIL.
- Whether extracted originals are deleted as they're re-saved, to lower peak
  disk use.
- How test PNG fixtures are written. The tool's own PNG writer plus a `tEXt`
  chunk is enough.
- Progress output during the run.
