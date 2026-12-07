# Preprocessing CLI Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build `uv run preprocess`. It turns `data/images+labels2016.rar` into `data/ball/`, `data/noball/` and one `labels.csv` holding one box per image. Every image is re-saved losslessly without metadata, and exact duplicates are removed.

**Architecture:** One command, in four steps:
1. Unpack the archive with `bsdtar` into `<out>/.preprocess-tmp/`.
2. Build the dataset there. This is a pure pipeline over an extracted folder:
   - collect labels;
   - hash the decoded images;
   - drop exact duplicates;
   - re-save each image as a minimal PNG and verify it;
   - write `labels.csv`.
3. Swap the result into `<out>`.
4. Always delete the staging folder.

**Tech Stack:**
- Python 3.13, `uv` (build backend `uv_build`).
- `mlx-data` 0.2.0 for decoding, `numpy`, stdlib `zlib`/`hashlib`/`csv`/`argparse`/`concurrent.futures`.
- `bsdtar` from macOS for unpacking.
- `pytest` for tests.

**Spec:** `docs/superpowers/specs/2026-12-07-preprocessing-cli-design.md`. Read it before starting any task.

## Global Constraints

**Platform and dependencies**
- Python `>=3.13`. Runtime dependencies are `mlx-data>=0.2.0` and `numpy` only. PNG writing uses stdlib `zlib`. No Pillow, no OpenCV.
- Extraction uses `bsdtar` (`bsdtar -xf ARCHIVE -C DEST`). Never use mlx-data `save_image`, which writes lossy JPEG.

**Images**
- All images are `480×640×3 uint8` (`IMAGE_HEIGHT = 480`, `IMAGE_WIDTH = 640`). Anything else is a hard error.
- Output PNGs contain only the chunks `IHDR`, `IDAT`, `IEND`: 8-bit RGB (colour type 2), non-interlaced.
- Loading an output PNG with mlx-data must give exactly the array that loading the original gives.

**Output layout**
- `<out>/ball/NNNNN.png`, `<out>/noball/NNNNN.png` and `<out>/labels.csv`.
- `NNNNN` is 5 digits, zero-padded and 1-based. It's one sequence across both folders, in sorted order of the original archive-relative POSIX path (plain Python `str` ordering).

**`labels.csv` format**
- UTF-8, comma-separated, `\n` line endings.
- Header `img,ball,x1,y1,x2,y2`, rows sorted by number.
- `ball` is `true`/`false`. The coordinate fields are empty when `ball` is `false`.

**Determinism and safety**
- The same archive and flags produce byte-identical outputs.
- The `.rar` is never modified.
- Every hard error is a `PreprocessError`. The CLI prints `error: <message>` to stderr and exits 1.

## Review Focus

These are the five failure modes most likely to bite a user. No spec rule tests them directly; each one is pinned by a test in the task named.

1. **An interrupted or failed run** (Ctrl-C, a bad label, a disk error mid-run). Existing outputs and the archive stay untouched, `.preprocess-tmp/` is deleted and the exit code is non-zero. Covered in Task 7.
2. **Rerunning over existing or partial outputs**, e.g. only `labels.csv` left over. The run refuses without `--force`, names the existing items and changes nothing. With `--force` it replaces them. Covered in Task 7.
3. **Running from another folder, or with a mistyped archive path.** The error reads `archive not found: <path>`, exits 1 and creates nothing (not even `--out`). Covered in Task 7.
4. **Stray label files** (`labels.csv.backup`, `labels - Kopie.csv`) and trailing blank lines in CSVs. These are ignored, not read, double-counted or reported as errors. Covered in Tasks 1 and 3.
5. **A zero-length diameter label, or a box that is empty after clipping.** This is a hard error that names the image, never a row breaking `x1 < x2`. Covered in Tasks 4 and 6. This applies the output contract (`x1 < x2`, `y1 < y2`) to unclipped boxes too; rule 4 of the spec only mentions the clipped case.

---

## File Structure

```
pyproject.toml                         modify: build system, numpy, script, pytest config
.gitignore                             create
src/ball_detection/__init__.py         create (empty)
src/ball_detection/preprocess/__init__.py   create (empty)
src/ball_detection/preprocess/common.py     PreprocessError, IMAGE_HEIGHT, IMAGE_WIDTH
src/ball_detection/preprocess/labels.py     parse labels.csv, index images, per-image rules → Sample list
src/ball_detection/preprocess/pngio.py      load via mlx-data, minimal PNG encoder, verified re-save
src/ball_detection/preprocess/boxes.py      diameter endpoints → box (optional clipping)
src/ball_detection/preprocess/dedup.py      hash decoded images, drop exact duplicates
src/ball_detection/preprocess/pipeline.py   build_dataset, labels.csv writer, Summary
src/ball_detection/preprocess/archive.py    bsdtar extraction
src/ball_detection/preprocess/cli.py        argparse, staging, --force swap, error reporting
tests/helpers.py                       png_chunks, with_text_chunks
tests/conftest.py                      fixture_tree fixture (mini archive layout)
tests/test_labels.py  tests/test_pngio.py  tests/test_boxes.py  tests/test_dedup.py
tests/test_pipeline.py  tests/test_cli.py  tests/test_realdata.py
```

---

### Task 1: Project setup and `labels.csv` row parsing

**Files:**
- Modify: `pyproject.toml`
- Create: `.gitignore`, `src/ball_detection/__init__.py`, `src/ball_detection/preprocess/__init__.py`, `src/ball_detection/preprocess/common.py`, `src/ball_detection/preprocess/labels.py`
- Test: `tests/test_labels.py`

**Interfaces:**
- Produces:
  - `common.PreprocessError(Exception)`, `common.IMAGE_HEIGHT = 480`, `common.IMAGE_WIDTH = 640`.
  - `labels.LabelRow`, a frozen dataclass: `line: int`, `filename: str`, `cls: str`, `points: tuple[int, int, int, int] | None`.
  - `labels.parse_label_file(path: Path) -> list[LabelRow]`.

- [ ] **Step 1: Set up the project**
  - In `pyproject.toml`, add:
    ```toml
    [build-system]
    requires = ["uv_build>=0.13.5,<0.14"]
    build-backend = "uv_build"

    [tool.pytest.ini_options]
    testpaths = ["tests"]
    markers = ["realdata: runs on data/images+labels2016.rar (slow, needs ~30 GB free disk)"]
    addopts = "-m 'not realdata'"
    ```
  - Run `uv add numpy` and `uv add --dev pytest`.
  - Create `.gitignore` with these lines: `data/`, `.venv/`, `.DS_Store`, `__pycache__/`, `.pytest_cache/`.
  - Create the empty `__init__.py` files and `common.py`.

- [ ] **Step 2: Write the failing tests** in `tests/test_labels.py`

```python
def write(p, text): p.write_bytes(text.replace("\n", "\r\n").encode()); return p

def test_parse_both_row_shapes_crlf_and_blank_lines(tmp_path):
    f = write(tmp_path / "labels.csv",
        "a.png;1454538950537;175586236;Ball;384;459;413;433;ball\n"
        "a.png;1454538950537;175586236;HardBall\n"
        "b.png;1454525172651;175586236;NoBall\n"
        "c.png;1;x;Ignore\n"
        "a.png;1;x;Cross;335;57;335;57;cross\n"
        "\n")
    assert parse_label_file(f) == [
        LabelRow(1, "a.png", "Ball", (384, 459, 413, 433)),
        LabelRow(2, "a.png", "HardBall", None),
        LabelRow(3, "b.png", "NoBall", None),
        LabelRow(4, "c.png", "Ignore", None),
        LabelRow(5, "a.png", "Cross", (335, 57, 335, 57)),
    ]

@pytest.mark.parametrize("row", [
    "a.png;1;x;Ball",                      # Ball without coordinates
    "a.png;1;x;NoBall;1;2;3;4;ball",       # NoBall with coordinates
    "a.png;1;x;Foo",                       # unknown class
    "a.png;1;x;Ball;1;2;three;4;ball",     # non-integer coordinate
    "a.png;1;x;Ball;1;2",                  # wrong field count
])
def test_malformed_row_is_error_with_location(tmp_path, row):
    f = write(tmp_path / "labels.csv", "b.png;1;x;NoBall\n" + row + "\n")
    with pytest.raises(PreprocessError, match=r"labels\.csv:2"):
        parse_label_file(f)
```

- [ ] **Step 3: Run the tests to verify they fail**

Run `uv run pytest tests/test_labels.py -v`.
Expected: FAIL with an ImportError for `parse_label_file`.

- [ ] **Step 4: Implement `parse_label_file(path: Path) -> list[LabelRow]` in `labels.py`**
  - Read the file as UTF-8. A decode error becomes `PreprocessError` naming the path.
  - Use `splitlines()` and skip lines that are empty after `strip()`.
  - Split each line on `;`.
  - Rows with 9 fields: the class must be `Ball` or `Cross`, and fields 4–7 are ints.
  - Rows with 4 fields: the class must be `NoBall`, `HardBall` or `Ignore`.
  - Anything else raises `PreprocessError(f"{path}:{line}: malformed row: {text!r}")`. Line numbers are 1-based over the physical lines.

- [ ] **Step 5: Run the tests to verify they pass**

Run `uv run pytest tests/test_labels.py -v`.
Expected: all PASS.

- [ ] **Step 6: Commit**

```bash
git add .gitignore .python-version pyproject.toml uv.lock src tests docs
git commit -m "feat: project setup and labels.csv row parser"
```

---

### Task 2: PNG I/O (load, minimal encoder, verified re-save)

**Files:**
- Create: `src/ball_detection/preprocess/pngio.py`, `tests/helpers.py`
- Test: `tests/test_pngio.py`

**Interfaces:**
- Consumes: `PreprocessError`, `IMAGE_HEIGHT`, `IMAGE_WIDTH` from `common`.
- Produces:
  - `pngio.load_image(path: Path) -> np.ndarray`: mlx-data decode. It raises `PreprocessError` naming the path when mlx-data raises `RuntimeError`.
  - `pngio.encode_png(image: np.ndarray) -> bytes`: H×W×3 uint8 in, PNG bytes out.
  - `pngio.resave_image(src: Path, dst: Path) -> None`.
  - `tests/helpers.png_chunks(data: bytes) -> list[str]`: chunk types in order.
  - `tests/helpers.with_text_chunks(png: bytes, text: dict[str, str]) -> bytes`: inserts `tEXt` chunks right after `IHDR`, like the originals.

- [ ] **Step 1: Write the helpers and the failing tests** in `tests/test_pngio.py`

```python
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
```

- [ ] **Step 2: Run the tests to verify they fail**

Run `uv run pytest tests/test_pngio.py -v`.
Expected: FAIL with an ImportError.

- [ ] **Step 3: Implement `pngio.py`**
  - `load_image`: `dx.buffer_from_vector([{"f": str(path).encode()}]).load_image("f")[0]["f"]`.
  - `encode_png` uses the PNG Sub filter on every row with zlib level 6. This measured about 25 % smaller than the originals. Chunk layout: `len(4 bytes, big-endian) + type + data + crc32(type + data)`. Filter core:
    ```python
    rows = image.reshape(h, w * 3)
    filtered = rows.copy()
    filtered[:, 3:] = rows[:, 3:] - rows[:, :-3]          # uint8 wraps mod 256 = Sub filter
    raw = np.hstack([np.ones((h, 1), np.uint8), filtered]).tobytes()   # filter byte 1 per row
    idat = zlib.compress(raw, 6)
    ```
  - `resave_image` takes these steps:
    1. Load `src` and check its shape is `(480, 640, 3)` and its dtype is `uint8`. Otherwise raise `PreprocessError(f"{src}: expected shape (480, 640, 3) uint8, got {shape} {dtype}")`.
    2. Write `encode_png` output to `dst`.
    3. Reload `dst` and compare it with `np.array_equal`. Otherwise raise `PreprocessError(f"{src}: re-saved image differs from original")`.

  Call `encode_png` through the module, not a captured reference, so the monkeypatch test works.

- [ ] **Step 4: Run the tests to verify they pass**

Run `uv run pytest tests/test_pngio.py -v`.
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add src/ball_detection/preprocess/pngio.py tests/helpers.py tests/test_pngio.py
git commit -m "feat: lossless minimal PNG re-save verified with mlx-data"
```

---

### Task 3: Collect samples (image index, label files, per-image rules)

**Files:**
- Modify: `src/ball_detection/preprocess/labels.py`
- Create: `tests/conftest.py`
- Test: `tests/test_labels.py`

**Interfaces:**
- Consumes: `parse_label_file`, `LabelRow` (Task 1); `encode_png` (Task 2, used only in the fixture); `tests/helpers.with_text_chunks`.
- Produces:
  - `labels.Sample`, a frozen dataclass: `original: str` (POSIX path relative to the extracted root), `ball: bool`, `diameter: tuple[int, int, int, int] | None` (set iff `ball`).
  - `labels.LabelStats`, a frozen dataclass: `images_read: int`, `skipped_missing_image: int`, `dropped_multi_ball: int`, `dropped_unlabeled: int`.
  - `labels.collect_samples(root: Path) -> tuple[list[Sample], LabelStats]`. Samples are sorted by `original`.
  - The `fixture_tree(tmp_path) -> Path` fixture in `tests/conftest.py`, reused by Tasks 6 and 7.

- [ ] **Step 1: Write the `fixture_tree` fixture** in `tests/conftest.py`

The fixture builds the tree under `tmp_path / "tree"` and returns that path. Each image is `np.full((480, 640, 3), value, np.uint8)`, encoded with `encode_png` and given `tEXt` `pitch`/`roll` chunks. All CSVs use CRLF and end with a blank line. Timestamp and labeler are arbitrary (`1;x`).

| file | pixel value | tEXt pitch |
|-|-|-|
| `SetA/a1.png` | 10 | 0.1 |
| `SetA/a2.png` | 20 | 0.1 |
| `SetA/a3.png` | 30 | 0.1 |
| `SetA/orphan.png` | 60 | 0.1 |
| `false/SetB/n1.png` | 40 | 0.1 |
| `false/SetB/n2.png` | 40 | **0.2** (same pixels, different bytes) |
| `false/SetB/Game1/n3.png` | 50 | 0.1 |

`SetA/labels.csv` rows:
- `a1.png;1;x;Ball;384;459;413;433;ball`
- `a1.png;1;x;HardBall`
- `a1.png;1;x;Cross;335;57;335;57;cross`
- `a2.png;1;x;Ball;100;200;100;180;ball`
- `a2.png;1;x;Ball;300;200;300;180;ball`
- `a3.png;1;x;Ball;59;333;-27;350;ball`
- `gone.png;1;x;Ignore`
- `missing.png;1;x;Ball;1;2;3;4;ball`

`SetA/labels.csv.backup` and `SetA/labels - Kopie.csv` each contain only `a1.png;1;x;NoBall`. Reading them would be a hard error, so a passing test proves they're ignored.

`false/SetB/labels.csv` rows: `n1.png;1;x;NoBall`, `n2.png;1;x;NoBall`, `n3.png;1;x;NoBall`. `n3` lives in `Game1/`.

- [ ] **Step 2: Write the failing tests** (append to `tests/test_labels.py`)

```python
def test_collect_samples_fixture(fixture_tree):
    samples, stats = collect_samples(fixture_tree)
    assert samples == [
        Sample("SetA/a1.png", True, (384, 459, 413, 433)),
        Sample("SetA/a3.png", True, (59, 333, -27, 350)),
        Sample("false/SetB/Game1/n3.png", False, None),
        Sample("false/SetB/n1.png", False, None),
        Sample("false/SetB/n2.png", False, None),
    ]
    assert stats == LabelStats(images_read=7, skipped_missing_image=1,
                               dropped_multi_ball=1, dropped_unlabeled=1)

def test_ball_row_under_false_is_error(fixture_tree):
    (fixture_tree / "false/SetB/labels.csv").write_bytes(b"n1.png;1;x;Ball;1;2;3;4;ball\r\n")
    with pytest.raises(PreprocessError, match="false/"):
        collect_samples(fixture_tree)

def test_noball_row_outside_false_is_error(fixture_tree):
    (fixture_tree / "SetA/labels.csv").write_bytes(b"a1.png;1;x;NoBall\r\n")
    with pytest.raises(PreprocessError, match="NoBall"):
        collect_samples(fixture_tree)

def test_duplicate_filename_in_archive_is_error(fixture_tree):
    (fixture_tree / "false/SetB/Game1/n1.png").write_bytes((fixture_tree / "false/SetB/n1.png").read_bytes())
    with pytest.raises(PreprocessError, match="n1.png"):
        collect_samples(fixture_tree)

def test_image_in_two_label_files_is_error(fixture_tree):
    (fixture_tree / "false/SetB/Game1/labels.csv").write_bytes(b"n3.png;1;x;NoBall\r\n")
    with pytest.raises(PreprocessError, match="more than one labels.csv"):
        collect_samples(fixture_tree)

def test_image_outside_csv_subtree_counts_as_missing(fixture_tree):
    (fixture_tree / "false/SetC").mkdir()
    (fixture_tree / "false/SetC/labels.csv").write_bytes(b"n1.png;1;x;NoBall\r\n")
    _, stats = collect_samples(fixture_tree)
    assert stats.skipped_missing_image == 2
```

- [ ] **Step 3: Run the tests to verify they fail**

Run `uv run pytest tests/test_labels.py -v`.
Expected: the new tests FAIL with an ImportError for `collect_samples`.

- [ ] **Step 4: Implement `collect_samples(root: Path) -> tuple[list[Sample], LabelStats]`** with these rules:
  1. **Index images.** Index every `*.png` under `root` by filename. A filename seen twice raises a `PreprocessError` naming it. `images_read` is the number of indexed PNGs.
  2. **Read label files.** Read only files whose name is exactly `labels.csv`. Skip `HardBall`, `Ignore` and `Cross` rows before lookup.
  3. **Look up images.** A `Ball` or `NoBall` row's image is found by filename and must lie under that CSV's folder. Otherwise `skipped_missing_image += 1`.
  4. **One label file per image.** If an image gets `Ball`/`NoBall` rows from two different `labels.csv` files, raise `PreprocessError` with `more than one labels.csv` and both CSV paths.
  5. **Check folders.** A `Ball` row whose image path starts with `false/` raises a `PreprocessError` with `false/`. A `NoBall` row whose image path doesn't start with `false/` raises a `PreprocessError` with `NoBall`. Both messages include the CSV path and line.
  6. **Decide per image.**
     - One `Ball` row → `Sample(..., True, points)`.
     - Two or more → `dropped_multi_ball += 1`.
     - Only `NoBall` → `Sample(..., False, None)`.
     - Indexed but no rows → `dropped_unlabeled += 1`.

- [ ] **Step 5: Run the tests to verify they pass**

Run `uv run pytest tests/test_labels.py -v`.
Expected: all PASS.

- [ ] **Step 6: Commit**

```bash
git add src/ball_detection/preprocess/labels.py tests/conftest.py tests/test_labels.py
git commit -m "feat: collect samples from label files with per-image rules"
```

---

### Task 4: Diameter → box conversion

**Files:**
- Create: `src/ball_detection/preprocess/boxes.py`
- Test: `tests/test_boxes.py`

**Interfaces:**
- Consumes: `PreprocessError`, `IMAGE_WIDTH`, `IMAGE_HEIGHT`.
- Produces: `boxes.diameter_to_box(points: tuple[int, int, int, int], clip: bool) -> tuple[int, int, int, int]`.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.parametrize("points, unclipped, clipped", [
    ((384, 459, 413, 433), (379, 426, 418, 466), (379, 426, 418, 466)),
    ((413, 433, 384, 459), (379, 426, 418, 466), (379, 426, 418, 466)),   # reversed endpoints
    ((59, 333, -27, 350), (-28, 297, 60, 386), (0, 297, 60, 386)),        # partly out left
    ((600, 470, 630, 500), (593, 463, 637, 507), (593, 463, 637, 479)),   # partly out bottom
])
def test_diameter_to_box(points, unclipped, clipped):
    assert diameter_to_box(points, clip=False) == unclipped
    assert diameter_to_box(points, clip=True) == clipped

@pytest.mark.parametrize("clip", [False, True])
def test_zero_length_diameter_is_error(clip):
    with pytest.raises(PreprocessError, match="empty box"):
        diameter_to_box((10, 10, 10, 10), clip=clip)

def test_box_entirely_outside_is_error_only_when_clipped():
    assert diameter_to_box((-50, 10, -40, 10), clip=False) == (-50, 5, -40, 15)
    with pytest.raises(PreprocessError, match="empty box"):
        diameter_to_box((-50, 10, -40, 10), clip=True)
```

- [ ] **Step 2: Run the tests to verify they fail**

Run `uv run pytest tests/test_boxes.py -v`.
Expected: FAIL with an ImportError.

- [ ] **Step 3: Implement `diameter_to_box`**
  - Compute `cx=(a+c)/2`, `cy=(b+d)/2`, `r=hypot(c-a, d-b)/2`.
  - The box is `floor(cx-r), floor(cy-r), ceil(cx+r), ceil(cy+r)`.
  - With `clip`, apply `max(0, ·)` to x1 and y1, `min(639, ·)` to x2 and `min(479, ·)` to y2.
  - If `x1 >= x2` or `y1 >= y2`, raise `PreprocessError(f"empty box from diameter {points}")`.

- [ ] **Step 4: Run the tests to verify they pass**

Run `uv run pytest tests/test_boxes.py -v`.
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add src/ball_detection/preprocess/boxes.py tests/test_boxes.py
git commit -m "feat: convert diameter labels to boxes with optional clipping"
```

---

### Task 5: Hash decoded images and drop exact duplicates

**Files:**
- Create: `src/ball_detection/preprocess/dedup.py`
- Test: `tests/test_dedup.py`

**Interfaces:**
- Consumes: `Sample` (Task 3); `PreprocessError`; `encode_png` and `with_text_chunks` (tests only).
- Produces:
  - `dedup.hash_images(root: Path, originals: Sequence[str]) -> dict[str, str]`: original → SHA-256 hex of the decoded array bytes.
  - `dedup.DedupStats`, a frozen dataclass: `dropped_duplicate: int`, `dropped_duplicate_conflict: int`.
  - `dedup.drop_exact_duplicates(samples: Sequence[Sample], hashes: Mapping[str, str]) -> tuple[list[Sample], DedupStats]`.

- [ ] **Step 1: Write the failing tests**

```python
def test_hash_ignores_metadata_but_not_pixels(tmp_path):
    a = encode_png(np.full((480, 640, 3), 7, np.uint8))
    (tmp_path / "x.png").write_bytes(with_text_chunks(a, {"pitch": "1"}))
    (tmp_path / "y.png").write_bytes(with_text_chunks(a, {"pitch": "2"}))
    (tmp_path / "z.png").write_bytes(encode_png(np.full((480, 640, 3), 8, np.uint8)))
    h = hash_images(tmp_path, ["x.png", "y.png", "z.png"])
    assert h["x.png"] == h["y.png"] != h["z.png"]

def test_hash_rejects_wrong_shape_and_corrupt(tmp_path):
    (tmp_path / "s.png").write_bytes(encode_png(np.zeros((2, 2, 3), np.uint8)))
    with pytest.raises(PreprocessError, match=r"s\.png"):
        hash_images(tmp_path, ["s.png"])
    (tmp_path / "bad.png").write_bytes(b"junk")
    with pytest.raises(PreprocessError, match=r"bad\.png"):
        hash_images(tmp_path, ["bad.png"])

def test_drop_exact_duplicates_keeps_first_and_drops_conflicts():
    s = [Sample("a", True, (1, 2, 3, 4)), Sample("b", True, (5, 6, 7, 8)),
         Sample("c", False, None), Sample("d", False, None),
         Sample("e", True, (1, 2, 3, 4)), Sample("f", False, None)]
    hashes = {"a": "h1", "b": "h1", "c": "h2", "d": "h2", "e": "h3", "f": "h3"}
    kept, stats = drop_exact_duplicates(s, hashes)
    assert kept == [s[0], s[2]]
    assert stats == DedupStats(dropped_duplicate=2, dropped_duplicate_conflict=2)
```

- [ ] **Step 2: Run the tests to verify they fail**

Run `uv run pytest tests/test_dedup.py -v`.
Expected: FAIL with an ImportError.

- [ ] **Step 3: Implement `dedup.py`**
  - **`hash_images`** uses an mlx-data stream: a buffer of `{"rel": rel.encode(), "file": rel.encode()}`, then `.to_stream().load_image("file", prefix=f"{root}/").prefetch(16, os.cpu_count())`.
    - Map results back through `"rel"`, because prefetch may reorder.
    - A `RuntimeError` from the stream becomes a `PreprocessError` with mlx-data's message, which contains the path.
    - Check every array's shape and dtype as in `resave_image`.
  - **`drop_exact_duplicates`** groups samples by hash.
    - If a group has both `ball` values, drop all of it: `dropped_duplicate_conflict += len(group)`.
    - Otherwise keep the member whose `original` sorts first: `dropped_duplicate += len(group) - 1`.
    - Return the kept samples in input order.

- [ ] **Step 4: Run the tests to verify they pass**

Run `uv run pytest tests/test_dedup.py -v`.
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add src/ball_detection/preprocess/dedup.py tests/test_dedup.py
git commit -m "feat: drop exact duplicates by decoded-pixel hash"
```

---

### Task 6: Pipeline: build the dataset from an extracted folder

**Files:**
- Create: `src/ball_detection/preprocess/pipeline.py`
- Modify: `tests/helpers.py` (add `EXPECTED_CSV`, shown in Step 1, so Task 7 can import it)
- Test: `tests/test_pipeline.py`

**Interfaces:**
- Consumes:
  - `collect_samples`, `Sample`, `LabelStats` (Task 3);
  - `diameter_to_box` (Task 4);
  - `hash_images`, `drop_exact_duplicates`, `DedupStats` (Task 5);
  - `resave_image`, `load_image` (Task 2);
  - `fixture_tree` (Task 3).
- Produces:
  - `pipeline.Summary`, a frozen dataclass: `images_read`, `skipped_missing_image`, `dropped_multi_ball`, `dropped_unlabeled`, `dropped_duplicate`, `dropped_duplicate_conflict: int`, `boxes_clipped: int | None` (`None` when clipping is off), `ball: int`, `noball: int`.
  - `pipeline.build_dataset(extracted: Path, result: Path, clip: bool, workers: int | None = None) -> Summary`. `result` must not exist; it gets `ball/`, `noball/` and `labels.csv`.
  - `pipeline.write_labels_csv(path: Path, rows: Sequence[tuple[str, bool, tuple[int, int, int, int] | None]]) -> None`.
  - `pipeline.format_summary(summary: Summary) -> str`.

- [ ] **Step 1: Write the failing tests**

```python
# tests/helpers.py
EXPECTED_CSV = (
    "img,ball,x1,y1,x2,y2\n"
    "ball/00001.png,true,379,426,418,466\n"
    "ball/00002.png,true,-28,297,60,386\n"
    "noball/00003.png,false,,,,\n"
    "noball/00004.png,false,,,,\n"
)

# tests/test_pipeline.py
def test_build_dataset_fixture(fixture_tree, tmp_path):
    out = tmp_path / "result"
    summary = build_dataset(fixture_tree, out, clip=False, workers=2)
    assert summary == Summary(images_read=7, skipped_missing_image=1, dropped_multi_ball=1,
                              dropped_unlabeled=1, dropped_duplicate=1, dropped_duplicate_conflict=0,
                              boxes_clipped=None, ball=2, noball=2)
    assert (out / "labels.csv").read_text() == EXPECTED_CSV
    assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()) == [
        "ball/00001.png", "ball/00002.png", "labels.csv", "noball/00003.png", "noball/00004.png"]
    for new, orig in [("ball/00001.png", "SetA/a1.png"), ("ball/00002.png", "SetA/a3.png"),
                      ("noball/00003.png", "false/SetB/Game1/n3.png"), ("noball/00004.png", "false/SetB/n1.png")]:
        assert png_chunks((out / new).read_bytes()) == ["IHDR", "IDAT", "IEND"]
        assert np.array_equal(load_image(out / new), load_image(fixture_tree / orig))

def test_build_dataset_clipped(fixture_tree, tmp_path):
    summary = build_dataset(fixture_tree, tmp_path / "r", clip=True, workers=2)
    assert summary.boxes_clipped == 1
    assert (tmp_path / "r/labels.csv").read_text().splitlines()[2] == "ball/00002.png,true,0,297,60,386"

def test_build_dataset_is_deterministic(fixture_tree, tmp_path):
    build_dataset(fixture_tree, tmp_path / "r1", clip=False, workers=2)
    build_dataset(fixture_tree, tmp_path / "r2", clip=False, workers=1)
    for p in (tmp_path / "r1").rglob("*"):
        if p.is_file():
            assert p.read_bytes() == (tmp_path / "r2" / p.relative_to(tmp_path / "r1")).read_bytes()

def test_empty_box_error_names_image(fixture_tree, tmp_path):
    csv = fixture_tree / "SetA/labels.csv"
    csv.write_bytes(csv.read_bytes().replace(b"384;459;413;433", b"10;10;10;10"))
    with pytest.raises(PreprocessError, match=r"SetA/a1\.png"):
        build_dataset(fixture_tree, tmp_path / "r", clip=False, workers=1)

def test_format_summary():
    s = Summary(7, 1, 1, 1, 1, 0, 1, 2, 2)
    assert format_summary(s) == (
        "images read: 7\n"
        "label rows skipped (image missing): 1\n"
        "dropped (multiple balls): 1\n"
        "dropped (no label): 1\n"
        "dropped (exact duplicate): 1\n"
        "dropped (duplicate with conflicting labels): 0\n"
        "boxes clipped: 1\n"
        "ball: 2\n"
        "noball: 2")
    assert "boxes clipped" not in format_summary(dataclasses.replace(s, boxes_clipped=None))
```

- [ ] **Step 2: Run the tests to verify they fail**

Run `uv run pytest tests/test_pipeline.py -v`.
Expected: FAIL with an ImportError.

- [ ] **Step 3: Implement `pipeline.py`**

`build_dataset` takes these steps:
1. Call `collect_samples`, then `hash_images` over all sample originals, then `drop_exact_duplicates`.
2. Number the kept samples `1..n` in their sorted order. The folder is `ball` or `noball`, and the name is `f"{i:05d}.png"`.
3. For ball samples, compute `diameter_to_box(diameter, clip)`. Re-raise a `PreprocessError` from it as `PreprocessError(f"{sample.original}: {e}")`. When `clip` is on, `boxes_clipped` counts boxes where the clipped and unclipped results differ.
4. Create `result/ball` and `result/noball`.
5. Re-save the images by running `resave_image(extracted / original, result / folder / name)` on a `concurrent.futures.ProcessPoolExecutor(max_workers=workers)`. Use `pool.map` with `chunksize=64` and consume the results so errors surface.
6. Call `write_labels_csv`, which uses `csv.writer(f, lineterminator="\n")`: `true`/`false`, and empty strings for missing coordinates.

`format_summary` produces exactly the text in the test.

- [ ] **Step 4: Run the tests to verify they pass**

Run `uv run pytest tests/test_pipeline.py -v`.
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add src/ball_detection/preprocess/pipeline.py tests/helpers.py tests/test_pipeline.py
git commit -m "feat: build dataset with numbering, re-save and labels.csv"
```

---

### Task 7: CLI: extraction, staging, `--force` swap, error handling

**Files:**
- Create: `src/ball_detection/preprocess/archive.py`, `src/ball_detection/preprocess/cli.py`
- Modify: `pyproject.toml` (add `[project.scripts] preprocess = "ball_detection.preprocess.cli:main"`)
- Test: `tests/test_cli.py`

**Interfaces:**
- Consumes: `build_dataset`, `format_summary` (Task 6); `PreprocessError`; `fixture_tree`; `tests/helpers.EXPECTED_CSV` (Task 6).
- Produces:
  - `archive.extract_archive(archive: Path, dest: Path) -> None`.
  - `cli.main(argv: Sequence[str] | None = None) -> int`.
  - The constants `cli.DEFAULT_ARCHIVE = Path("data/images+labels2016.rar")`, `cli.STAGING_NAME = ".preprocess-tmp"` and `cli.OUTPUT_NAMES = ("ball", "noball", "labels.csv")`.

- [ ] **Step 1: Write the failing tests**

The `archive_zip` fixture (defined in `tests/test_cli.py`) zips `fixture_tree` with `zipfile` into `tmp_path / "src" / "archive.zip"`, using paths relative to the tree root. `bsdtar` extracts ZIP files as well as RAR, so this tests the real extraction path.

```python
def run(*args): return main([str(a) for a in args])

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
    out = tmp_path / "out"; out.mkdir(); (out / "labels.csv").write_text("old")
    assert run(archive_zip, "--out", out) == 1
    err = capsys.readouterr().err
    assert "labels.csv" in err and "--force" in err
    assert (out / "labels.csv").read_text() == "old" and not (out / "ball").exists()
    assert run(archive_zip, "--out", out, "--force") == 0
    assert (out / "labels.csv").read_text() == EXPECTED_CSV

def test_leftover_staging_is_removed(archive_zip, tmp_path):
    out = tmp_path / "out"; (out / ".preprocess-tmp/junk").mkdir(parents=True)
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
    def boom(*a, **k): raise PreprocessError("bad label")
    monkeypatch.setattr(cli, "build_dataset", boom)
    assert run(archive_zip, "--out", out, "--force") == 1
    assert (out / "labels.csv").read_text() == EXPECTED_CSV
    assert not (out / ".preprocess-tmp").exists()

def test_interrupt_cleans_staging(archive_zip, tmp_path, monkeypatch):
    def interrupt(*a, **k): raise KeyboardInterrupt
    monkeypatch.setattr(cli, "build_dataset", interrupt)
    with pytest.raises(KeyboardInterrupt):
        run(archive_zip, "--out", tmp_path / "out")
    assert not (tmp_path / "out/.preprocess-tmp").exists()

def test_clip_flag(archive_zip, tmp_path):
    assert run(archive_zip, "--out", tmp_path / "o", "--clip-boxes") == 0
    assert "ball/00002.png,true,0,297,60,386" in (tmp_path / "o/labels.csv").read_text()
```

- [ ] **Step 2: Run the tests to verify they fail**

Run `uv run pytest tests/test_cli.py -v`.
Expected: FAIL with an ImportError.

- [ ] **Step 3: Implement `extract_archive`**
  - If `shutil.which("bsdtar")` is `None`, raise `PreprocessError("bsdtar not found (it ships with macOS)")`.
  - Create `dest`, then run `subprocess.run(["bsdtar", "-xf", str(archive), "-C", str(dest)], capture_output=True, text=True)`.
  - A non-zero exit raises `PreprocessError(f"bsdtar failed ({code}): {stderr tail}")`.

- [ ] **Step 4: Implement `main`** in this order:
  1. Parse the arguments: positional `archive` (`nargs="?"`, default `DEFAULT_ARCHIVE`), `--out`, `--clip-boxes`, `--force`.
  2. If the archive is not a file: `error: archive not found: <path>`, return 1.
  3. Set `out = args.out or archive.parent` and run `out.mkdir(parents=True, exist_ok=True)`.
  4. Collect any `OUTPUT_NAMES` that already exist. If there are some and `--force` is off: `error: <names> already exist in <out>; use --force to replace`, return 1.
  5. Delete any existing `out/STAGING_NAME`, then create it.
  6. In `try`:
     - extract to `staging/"extracted"`;
     - call `build_dataset(staging/"extracted", staging/"result", args.clip_boxes)`;
     - remove the existing outputs (`rmtree` for folders, `unlink` for the file);
     - rename each `staging/"result"/name` to `out/name`;
     - print `format_summary`;
     - return 0.
  7. `except (PreprocessError, OSError) as e`: print `error: {e}` to stderr and return 1.
  8. `finally`: `shutil.rmtree(staging, ignore_errors=True)`.

  Call `build_dataset` through the `cli` module's own global name, so the monkeypatch tests work.

- [ ] **Step 5: Add the console script**

Add `[project.scripts] preprocess = "ball_detection.preprocess.cli:main"`, then run `uv sync`.

Run `uv run preprocess --help`.
Expected: exit 0, and the usage lists `--out`, `--clip-boxes` and `--force`.

- [ ] **Step 6: Run the full suite**

Run `uv run pytest -v`.
Expected: all PASS. The `realdata` tests are deselected.

- [ ] **Step 7: Commit**

```bash
git add pyproject.toml uv.lock src/ball_detection/preprocess/archive.py src/ball_detection/preprocess/cli.py tests/test_cli.py
git commit -m "feat: preprocess CLI with staging, --force and --clip-boxes"
```

---

### Task 8: Real-data acceptance test

**Files:**
- Test: `tests/test_realdata.py`

**Interfaces:**
- Consumes: `cli.main` (Task 7), `load_image` (Task 2), `tests/helpers.png_chunks`.

The expected values below were computed from the real archive during design. Row `02515` is `RoHOW2015C/RoHOW2015SoftFoamG1G_SoftFoamTests_00979969_U.png`, a ball cut off at the left edge.

- [ ] **Step 1: Write the test**

```python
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
```

The identical-reload check runs inside the pipeline for every image (Task 2's `resave_image`), so a passing run already proves it.

- [ ] **Step 2: Run the test on the real archive**

Run `uv run pytest -m realdata -v -s`. It needs about 30 GB free under the pytest temp folder and takes a few minutes.
Expected: PASS.

If it fails, compare the printed summary with the expected lines before changing any code. The design's counts come from an independent exploration script, so a mismatch points to a rule bug, not a test bug.

- [ ] **Step 3: Commit**

```bash
git add tests/test_realdata.py
git commit -m "test: real-archive acceptance test"
```

- [ ] **Step 4: Produce the dataset in place**

Run `uv run preprocess`.
Expected: the summary matches Step 1. `data/ball/` (2,622 files), `data/noball/` (25,749 files) and `data/labels.csv` exist, `data/.preprocess-tmp/` does not, and `data/images+labels2016.rar` is unchanged.
