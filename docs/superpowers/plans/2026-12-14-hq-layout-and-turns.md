# HQ Collage Filter and Turned Faces Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Keep comic pages and collages out of the HQ review queues and training, and measure upside-down and sideways faces at the turn where they look upright.

**Architecture:** A new `manneko/pipeline/layout.py` tags whole images with the WD tagger and a gutter-line detector and writes `<data>/layout.csv`; one gate `excluded_ids(data)` is read by the app and the pose network. `estimate_pose` gains `--turns` (detect at 0/90/180/270°, best turn per face, roll mapped back); the turn travels through `pose_data` into `pose_net predict`, and the app uses the same detection.

**Tech Stack:** Python 3.12, numpy, OpenCV, torch + timm (WD tagger convnext_base), anime-face-detector, unittest.

**Spec:** docs/superpowers/specs/2026-12-14-hq-layout-and-turns-design.md

## Global Constraints

- Without the new flags or files, Danbooru (`data/`, `labels/`) behaves exactly as today: no `layout.csv` → nothing excluded; no `--turns` → same detections, same CSV columns, same predictions.
- Layout tags and threshold: `comic`, `4koma`, `2koma`, `collage`, `column_lineup`, `split_screen`; excluded when any is ≥ 0.35. Also record `upside-down`, `sideways`.
- Tagger input: whole image, padded white to a square, resized to 448×448 (INTER_AREA), BGR channel order, `x/255`, then `(x-0.5)/0.5`; model `timm.create_model("convnext_base", pretrained=False, num_classes=10861, act_layer="gelu_tanh")` with `models/wd-convnext-tagger-v3/model.safetensors`; sigmoid outputs; names from `selected_tags.csv`.
- Turns: 0, 90, 180, 270 (cv2.rotate codes). A turned detection must score ≥ upright score + 0.2 to win its overlap group (IoU > 0.3 in the original picture); upright wins ties. Faces keep upright order; a turned winner takes the beaten upright index; turned-only faces are appended.
- `turn` column is written only with `--turns`; readers treat a missing column or empty value as 0.
- HQ images are local only. Never move, delete or overwrite files in `data_hq/images`.
- `$PY = C:\Users\ceejc\head-angle-ref\.venv-gpu\Scripts\python.exe`; tests `& $PY -m unittest discover -s tests -t .` from the repo root, plus `& $PY -m manneko.pose.pose_net selftest`.
- Commit on `hq-branch` only.

## Review Focus

1. Appending `--turns` rows to an existing `results.csv` written without a `turn` column → refuse with a clear message (no silent column shift).
2. A human label already saved on an image that later becomes excluded → label kept, still used by `round`; only the queue stops offering that image.
3. A tagger that fails to load (missing model file) → `hq tag` stops with a clear message; `measure` stops at that step.
4. Face index stability: an image with only upright faces gets identical rows with and without `--turns` apart from the `turn` column.
5. A turned face in the review app: the sphere, the box and the landmarks line up with the original picture.

---

### Task 1: Collage filter

**Files:**
- Create: `manneko/pipeline/layout.py`
- Modify: `manneko/pipeline/hq.py` (`tag` subcommand; `measure` runs it first), `manneko/app.py` (queue + browser skip excluded), `manneko/pose/pose_net.py` (excluded faces blocked from the pseudo pool)
- Test: `tests/test_layout.py`

**Interfaces:**
- Produces: `layout.gutter_lines(img: np.ndarray) -> tuple[int, int]` (vertical, horizontal internal split lines); `layout.is_excluded(tags: dict[str, float], gutters: tuple[int, int]) -> str` (reason, "" if kept); `layout.tag_library(data: Path, batch: int = 16) -> dict` (counts; appends new ids to `data/layout.csv`); `layout.excluded_ids(data: Path) -> set[int]`.
- `layout.csv` columns: `id, comic, 4koma, 2koma, collage, column_lineup, split_screen, upside-down, sideways, gutters_v, gutters_h, excluded`.

- [ ] **Step 1: Failing tests** in `tests/test_layout.py`:
  - `test_gutters_strips`: a synthetic 600×900 image of 4 vertical strips (different flat colours with noise texture, separated by 8-px white gutters) → `gutter_lines(img)[0] >= 3`.
  - `test_gutters_grid`: a 2×3 grid of textured tiles with white gutters → both counts ≥ 1 and `is_excluded({}, counts) != ""`.
  - `test_gutters_plain`: a smooth single illustration-like image (gradient + random blobs, one straight edge that does not span the image) → `is_excluded({}, gutter_lines(img)) == ""`.
  - `test_tag_threshold`: `is_excluded({"comic": 0.36}, (0, 0)) != ""`, `is_excluded({"comic": 0.34, "upside-down": 0.9}, (0, 0)) == ""`.
  - `test_excluded_ids`: a temp `layout.csv` with one excluded and one kept row → `{excluded id}`; a missing file → `set()`.
- [ ] **Step 2: Run, confirm they fail.** `& $PY -m unittest tests.test_layout -v`
- [ ] **Step 3: Implement `layout.py`.** Gutter detector: a row or column counts as a split line when it lies between 5% and 95% of the image, ≥ 95% of its pixels are within ±10 grey levels of the line's median (or it is a strong straight edge spanning ≥ 95% of the image), and it is not part of a solid margin; merge adjacent lines into one. Excluded by gutters when ≥ 2 lines on one axis, or ≥ 1 on each axis. Tagger per the Global Constraints, batched, GPU if available; a missing model file raises `SystemExit("tagger model missing: <path>")`. `tag_library` skips ids already in `layout.csv`, appends rows as it goes, and prints progress.
- [ ] **Step 4: Gate.** `excluded_ids` read by: app `LabelQueue._load` (skip excluded ids), the reference browser's refs (`RefLibrary`), and `pose_net` real-face pool (`blocked |= excluded`). Danbooru has no `layout.csv`, so nothing changes. `hq tag [--data]` subcommand; `measure` runs `tag` as its first step.
- [ ] **Step 5: Tests pass** (focused + full suite + selftest).
- [ ] **Step 6: Commit** "hq: collage and comic filter (WD tagger + gutters)".

### Task 2: Turned detection in estimate_pose

**Files:**
- Modify: `manneko/pose/estimate_pose.py`
- Test: `tests/test_turns.py`

**Interfaces:**
- Produces: `turn_image(img, turn: int) -> np.ndarray`; `box_back(box, turn: int, w: int, h: int) -> list[float]` (turned-picture box → original-picture box; `w, h` = original size); `points_back(pts: np.ndarray, turn, w, h) -> np.ndarray`; `pose_back(pose: dict, turn: int) -> dict` (roll mapped into the original picture, wrapped to ±180; yaw and pitch unchanged); `detect_faces(detector, img, turns: bool, min_score: float, margin: float = 0.2) -> list[dict]` (each face: `bbox` original frame + score, `keypoints` in the solving frame, `turn`, `view` = the picture they were found in).
- CLI: `--turns`; with it `results.csv` rows carry `turn`.

- [ ] **Step 1: Failing tests** in `tests/test_turns.py`:
  - `test_box_back_roundtrip`: for each turn, a box drawn on a 300×200 picture, turned with `turn_image`, found by colour in the turned picture, mapped back with `box_back` → within 1 px of the original.
  - `test_pose_back_geometry`: project the template's 3D points with a known pose (yaw 30, pitch 10, roll 5) into a 400×400 picture, turn the 2D points as `turn_image` would for each turn, `solve_pose` in the turned frame, `pose_back` → yaw, pitch, roll within 1° of the known pose.
  - `test_detect_faces_merge`: a fake detector (callable returning fixed boxes per picture shape/turn) → an upright 0.8 face and a turned 0.9 face overlapping it → upright kept (margin); turned 0.95 vs upright 0.5 → turned wins and keeps the upright index; a turned-only 0.9 face → appended last; `turns=False` → exactly the upright list.
  - `test_append_without_turn_column`: `--turns` against an output folder whose `results.csv` lacks `turn` → `SystemExit` naming the file.
- [ ] **Step 2: Run, confirm they fail.**
- [ ] **Step 3: Implement.** `_analyze` uses `detect_faces`; for a turned face, `K` comes from the turned picture's size, `solve_pose` and `heuristic_angles` run on its keypoints, then `pose_back` (and the same mapping for `heur_roll`). Overlays only for turn-0 faces. Without `--turns`, output is byte-identical to today.
- [ ] **Step 4: Tests pass** (focused + full + selftest).
- [ ] **Step 5: Commit** "estimate_pose: --turns finds upside-down and sideways faces".

### Task 3: Turn through crops, network, app and measure

**Files:**
- Modify: `manneko/pose/pose_data.py`, `manneko/pose/landmark_cache.py` (if `library_faces` is the natural place to carry the turn), `manneko/pose/pose_net.py` (`predict` + CLI), `manneko/app.py` (`--turns`, `PoseService.analyze`), `manneko/pipeline/hq.py` (`measure` passes `--turns`), `launchers/8 - review hq faces.bat`, `.claude/launch.json` (`hq-review` adds `--turns`)
- Test: `tests/test_turns.py`

**Interfaces:**
- Consumes: Task 2's `detect_faces`, `points_back`, `pose_back`, the `turn` column.
- Produces: `real_index.npz` key `turn` (int degrees per crop; absent in old indexes = 0); `predict(model, crops, device, ..., turn_deg: np.ndarray | None = None)`.

- [ ] **Step 1: Failing tests:**
  - `test_index_turn`: `pose_data real` on a temp library whose `pose_fitted/results.csv` has a `turn` column → `real_index.npz["turn"]` matches; without the column → all zeros.
  - `test_predict_turn_seed`: a stub model that returns the identity rotation for any upright view → with `turn_deg=[180]` the returned roll is ±180; with `None` → identical output to today.
- [ ] **Step 2: Run, confirm they fail.**
- [ ] **Step 3: Implement.** In `predict`, crops with a non-zero turn get their first look turned upright by that amount (`turned` starts at the turn), and the turn is composed back exactly as the existing straighten step does. The `predict` CLI reads `turn` from the index when present. The app's `--turns` makes `PoseService.analyze` use `detect_faces(..., turns=True)`; the response's bbox and landmark points are in the original picture (`points_back`), the pose via `pose_back`. `measure` passes `--turns` to both estimate_pose passes.
- [ ] **Step 4: Tests pass** (focused + full + selftest).
- [ ] **Step 5: Commit** "hq: carry face turns through crops, network, app and measure".
