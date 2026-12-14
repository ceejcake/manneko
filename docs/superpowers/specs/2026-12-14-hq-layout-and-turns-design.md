# HQ library: collage filter and turned faces — design

## Why
While judging the pixiv part of the HQ library, the user found the low-confidence queue full of two kinds of junk:

1. **Comic pages and collages** (manga pages, 4koma, strips of faces side by side, portrait grids). In a random sample of 48 low-confidence pixiv faces, about 10 came from such pages.
2. **Turned faces** (upside-down, sideways). The landmark detector only knows upright faces, and the network straightens only heads it already sees as tilted, so both read a turned head as upright. Turning 400 random pixiv images 90/180/270° found 24 faces in 19 images that the upright pass missed or scored weakly. About 10 were real turned heads; the rest were hands, ornaments, or upright faces seen sideways.

## Goals
- Comic pages and collages leave the review queues, the reference browser and pseudo-label training. Their files stay; the filter is reversible.
- Turned heads are detected at the turn where they look upright, measured there, and their roll is reported in the original picture.
- Danbooru (`data/`) behaves exactly as today when no new flag is given.

## Non-goals
- Arbitrary-angle rotation (only 90° steps; the network's own straightening still handles the rest).
- Splitting comic panels into separate references.
- Deleting any image.

## Approaches considered
- **Collages.** (a) WD tagger tags on the whole image (`comic`, `4koma`, `2koma`, `collage`, `column_lineup`, `split_screen`); (b) a gutter-line detector; (c) both. On 24 test images the tagger's `comic` tag caught 7 of 8 manga/panel pages with no false alarms, but scored a vertical-strip collage only ~0.4 and missed a portrait grid. **Chosen: both**, tagger first, gutters to catch grids.
- **Turns.** (a) Hide images the tagger marks `upside-down`/`sideways` (loses the faces); (b) detect at four turns and keep the best turn per face. **Chosen: (b)**, user picked "both fixes".

## Design
### Collage filter
- `hq tag` scores every image of a library with the full WD tagger (`models/wd-convnext-tagger-v3`; whole image padded white to a square, 448 px, BGR, mean/std 0.5) and counts gutter lines. It appends to `<data>/layout.csv` (resumable; one row per image id) with the tag scores, the gutter counts and an `excluded` reason (empty = kept).
- Excluded when any layout tag ≥ 0.35, or the gutter detector finds a grid/strip layout.
- `upside-down` and `sideways` scores are recorded for information.
- One gate, `excluded_ids(data_dir)`: an empty set when `layout.csv` is missing (Danbooru). Read by the app's label queue, the reference browser, and the pose network's real-face pool (excluded faces get no pseudo-labels). Human labels already made on excluded images stay.
- `measure` runs `tag` first.

### Turned faces
- `estimate_pose --turns` detects at 0/90/180/270°. Detections are mapped back to the original picture and grouped by overlap. A turned detection wins its group only if it scores at least 0.2 above the upright one; upright wins ties.
- A turned winner is solved in the turned picture; its roll (and heuristic roll) is turned back into the original picture; yaw and pitch are unchanged; its box is the original-picture box.
- `results.csv` gains a `turn` column only with `--turns` (existing CSVs without it read as turn 0; appending to an old CSV without the column must not corrupt it).
- Face numbering stays stable: faces keep the upright detector's order; a turned winner takes the index of the upright detection it beat; faces found only when turned are appended.
- `pose_data real` records each crop's turn; `pose_net predict` gives turned crops their first look already turned upright (the existing straighten step then refines).
- The review app with `--turns` uses the same detection, so the page shows the turned reading; landmarks are mapped back to the original picture for display. The HQ launcher and the `hq-review` launch entry pass `--turns`.
- `measure` passes `--turns` for the HQ library.

## Left to the builder
- Gutter detector details and thresholds, tuned so the two known collage examples are caught and normal illustrations are not.
- Overlays for turned faces may be skipped.

## Rollout (controller)
Tag the library, move the old `pose`, `pose_fitted` and `pose_v2` folders aside (rename, not delete), remeasure with turns, and check the known examples.
