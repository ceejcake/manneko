<h1 align="center"><img src="docs/images/logo.webp" alt="Manneko" width="640"></h1>

<!-- TODO: one-line pitch, e.g. "Find anime drawings of a head at exactly the angle you need to draw." -->
Head-angle references for anime drawing: search a library of Danbooru illustrations by head yaw,
pitch and roll, and check or correct the estimated angle on a 3D head.

<!-- TODO: hero screenshot of the reference browser -->
![Reference browser](docs/images/browse.png)

- **Public beta:** [hyoseong.dev/manneko](https://hyoseong.dev/manneko) (reference browser only)
- **Status:** <!-- TODO: e.g. "early beta, local tools are Windows-first" -->

## Contents

- [Features](#features)
- [Quick start (Windows)](#quick-start-windows)
- [Using Manneko](#using-manneko)
- [How the angles are estimated](#how-the-angles-are-estimated)
- [Repository layout](#repository-layout)
- [Data and model weights](#data-and-model-weights)
- [Development](#development)
- [Portable copies](#portable-copies)
- [License and credits](#license-and-credits)

## Features

<!-- TODO: short list with a small image or GIF per feature -->

- **Reference browser:** filter tens of thousands of faces by yaw, pitch and roll, set the angle on a
  3D head, and get the closest drawings.
- **Pose checker:** upload any drawing, see the detected landmarks and the estimated angle on a
  Loomis or sphere head, and correct it.
- **Review queues:** low-confidence review, quality ratings and per-aspect ratings for curating the library.
- **Practice:** timed practice through the current results, saved drawings, "new to me" sorting.

<!-- TODO: screenshot of the pose checker -->
![Pose checker](docs/images/checker.png)

## Quick start (Windows)

1. Install Python 3.13 or 3.12 from python.org (tick "Add python.exe to PATH").
2. Double-click `launchers/1 - setup (run once).bat`. It installs the dependencies in `.venv`.
   Run setup again after moving the folder to a different PC.
3. Start one of the launchers:

| Launcher | What it starts |
|---|---|
| `launchers/2 - label faces.bat` | Pose checker (loads the face detector; without a GPU each image takes a second or two). Its Label queue opens the review page |
| `launchers/3 - browse references.bat` | Reference browser only; starts instantly |
| `launchers/4 - test weighted poses.bat` | Experimental landmark confidence weighting |
| `launchers/5 - test robust poses.bat` | Experimental robust fitting, port 8001 |
| `launchers/6 - adaptive face height.bat` | Experimental adaptive face height |
| `launchers/7 - preview v4.bat` | v4 pose estimates, port 8004 (GPU environment) |

The page opens at http://127.0.0.1:8000/. From a terminal in the repo root the same server is:

```powershell
.venv\Scripts\python.exe -m manneko.app                  # checker + browser
.venv\Scripts\python.exe -m manneko.app --no-detector    # browser only
```

The library images are not in git (see [Data and model weights](#data-and-model-weights)).

## Using Manneko

### Reference browser

<!-- TODO: screenshot of the filters and the 3D head -->

- Browser confidence ranks stored estimates. Since 2026-12-12 it is driven mainly by how closely the
  landmark solver and the pose network agree (see below). High starts at 80 and medium at 60. These
  are ranks, not probabilities.
- Face detail uses the short side of the visible crop, its share of image area, and edge strength at
  128 px. Limited means under 120 px, 1.5% area or 10 edge units; High requires 220 px, 5% area and
  14 units. These proxies can underrate soft styles and overrate noise. Run
  `python -m manneko.pipeline.scan_detail` after replacing images or updating pose boxes, then reload.
- Hide face and Restore face append to `labels/reference_reviews.jsonl`.

### Practice

Kept in this browser only; there are no accounts yet.

- Opening a drawing marks it Opened. Sort > "New to me, most confident first" puts unopened,
  high-confidence drawings first. Practice > Hide drawings I've opened removes them.
- Save (or B) in the viewer keeps a drawing; Practice > Saved only shows that set.
- Start timed practice steps through the current results with a countdown: Space pauses, arrows
  move, Esc ends.

### Straightened faces (on by default)

Range > "Straighten tilted faces" and Range > "Ignore roll" are both on by default; untick them to
see crops as drawn and to match roll within the Roll ± tolerance. Straightening is a display aid,
not part of the estimate. The checkbox or the viewer's
Straighten button turns grid crops and the viewer's image until the head sits upright. The
quarter-turn buttons show the picture unstraightened. Stored angles, matching and "Ignore roll" are
unaffected. It is exact for front views, where a roll is a turn of the picture and levelling the eye
line undoes it. A head turned to the side cannot be levelled by turning the picture alone: part of
its roll leans it toward or away from the viewer. So the turn goes from the eye line's angle on
screen for a front view down to only the roll's own part in the picture for a side view, and a
side-turned head keeps some slant. Yaw and pitch are never turned away: a face with no roll is
shown as drawn. The public site's grid crops are made straightened the same way
(`deploy/manneko/build.py`). Straightened crops are cached next to the plain ones in `data/thumbs`
(name ends in `_t<degrees>`).

### Human review

- Open the browser and select Start low-confidence review, or open a face and choose Review pose.
  Adjust the original orientation, even for mirrored search results. Enter saves, S skips in a queue,
  Edit review revises.
- Every correction happens on one page, `train.html`: the phone training page
  (`/manneko/train`), which `manneko.app` serves from the local libraries
  (`manneko/train_page.py`). Its header lists the queues. The checker's Label queue panel picks a
  queue and opens the same page. With a mouse and a wide window the picture sits beside the
  controls; `Shift`+drag or the wheel tilts the head. It needs no detector (`--no-detector` works).
- Clear, uncertain, hard and direct reviews can update browser matches when the face and image match.
  Corrections are appended to `labels/labels.jsonl`; the latest matching review wins. The CSV and
  detector weights are unchanged. Random test labels stay separate.
- Low-confidence queues omit hidden, skipped and labeled items, interleave up, down, rolled, profile
  and other poses, exclude poor ratings and favor a mix of artists.
- Use Reviewed only and turn off Use corrected angles for comparison.
- The Blind repeat queue asks again for evaluation faces (random and held-out labels)
  with no estimate or earlier label shown, to measure how consistent the labels are. Add other
  libraries with `--repeat-also DATA=LABELS`. Repeats go to `<labels>/repeats.jsonl` and leave
  `labels.jsonl` unchanged; `python -m manneko.eval.eval_repeats` scores them. `S` there saves
  "cannot tell". See [docs/pose-improvements.md](docs/pose-improvements.md#blind-repeats).

### Quality and aspect ratings

- The review page asks for the pose only. Rate quality in the browser or on the Keep / skip page.
- In the browser, Rate quality only shuffles visible, measured, unrated faces across all angles.
  Rating advances, S defers, Left goes back, Clear removes the current rating. Poor does not hide a face.
- Ratings go in `labels/quality.jsonl` (latest timestamp wins). Construction and Perspective scores go
  in `labels/aspects.jsonl`.

### Quick removal

In the browser, X removes the current face from the visible library and future review queues. Undo
remove restores the last removal in this tab. Hidden only shows removed faces for later restoration.
Removal leaves original images, quality ratings and pose labels intact.

### Keyboard shortcuts

| Key | Where | Action |
|---|---|---|
| `[` / `]` | Checker | Turn the image a quarter turn and rerun detection (Original restores) |
| `D` | Checker | Dim the reference to 35% or restore it |
| `L` | Checker | Switch Sphere / Loomis head |
| `Shift` + `1`-`9`, `Shift` + `0` | Checker | My angle confidence 1-10 (Clear removes it on the next save) |
| `1` / `2` / `3` | Browser (Rate quality) | Quality: Good / Acceptable / Poor |
| `Enter` | Review page | Save |
| `S` | Review page | Skip (Cannot tell in a blind repeat) |
| `←` `→`, `↑` `↓`, `Q` `E` | Review page | Yaw, pitch, roll in 5° steps (`Shift`: 1°) |
| `[` / `]`, `R`, `H`, `Backspace` | Review page | Turn the picture, reset, hide the head, go back |
| `X` | Browser | Remove the face from the library |
| `B` | Viewer | Save the drawing for practice |
| `Space`, arrows, `Esc` | Timed practice | Pause, move, end |

Labels use the original image's coordinate system; rotating in the viewer is for inspection only and
image files are never rotated. My angle confidence is stored as `human_confidence` in
`labels/labels.jsonl` (unrated counts as 0.5 in weighted evaluation).

## How the angles are estimated

<!-- TODO: diagram of solver + network -> fusion -> confidence -->
![Pose pipeline](docs/images/pipeline.png)

Two estimators feed the browser:

- **Solver:** anime face landmarks + a 3D head template (`manneko/pose/estimate_pose.py`).
- **Network:** `manneko/pose/pose_net.py`, a ConvNeXt that looks at the whole head crop. It starts
  from SmilingWolf/wd-convnext-tagger-v3 (Apache-2.0) and is trained on rendered 3D heads with exact
  angles, on real drawings where the solver is confident (yaw and roll only), and on Danbooru
  "profile" tags. The HQ branch also learns from the training partition of human labels.

`manneko/pose/pose_fusion.py` combines them: within 20 degrees of each other they are blended;
further apart, or when landmarks fail, the network is used. Their agreement drives the 0-100
confidence. `manneko/pose/fuse_pose.py` writes `data/pose_v2/results.csv`, which keeps every column
of the solver table and adds conf, source, gap, reasons and both raw estimates. Nothing in
`data/pose`, `data/pose_fitted` or `data/final.csv` is changed. The browser falls back to
`data/pose_fitted/results.csv` when the combined table is missing.

### Measured accuracy

Rotation error in degrees (`tools/logs/eval_final.txt`):

| Set | Solver | Combined |
|---|---|---|
| 80 human labels | 14.4 mean, 13% over 30, 4 with no pose | 10.4 mean, 2% over 30, none missing |
| Faces corrected by hand (55) | 20.8 mean | 12.7 mean |
| Unseen 3D characters (207) | 14.3 mean, 28 with no pose | 6.1 mean |
| Side views, yaw 70+ (29) | 25.1 mean, 9 with no pose | 7.8 mean |

Labels start from the solver's prediction, so they favour the solver; the real gain on drawings is
probably larger. On easy front-facing faces the two are about equal. Danbooru "profile" faces read as
side views (yaw 60+): 23% before, 89% now.

**Known weak spot:** pitch on real drawings. Short, big-eyed faces can still read as looking up when
both estimators agree, so "from below" results are the least trustworthy. Looking-down and side-view
results hold up well. More human labels on tilted heads would fix this.

### Live estimates in the checker

The checker uses both estimators too. Predicted is their combination; chips show each estimator's
own angles, how far apart they are, and the confidence. A face whose landmarks fail opens turned to
the network's estimate. Saved labels record `"estimator": "solver+network"`. `--no-network` keeps the
checker on the solver alone; `--solver-only` also switches the browser back to the solver's table.
The network needs `timm` and `models/pose_net/pose_net.pt`, and the app falls back to the solver when
either is missing (about 0.2 s extra per face on CPU).

The pose network re-measures a head that leans 25 degrees or more after turning it upright (twice if
it was far over) and adds the turn back. On renders turned 90 degrees its error fell from 50 to about
11 degrees. `pose_net.predict(..., straighten=0)` turns this off.

### Experimental variants

- **Templates:** the app uses `data/template_fitted.json` when present; `--original` compares with
  the stock template. `python -m manneko.eval.eval_labels` compares templates on saved random labels
  (`--reviews` for development labels).
- **Confidence weighting** (`--weighted`, launcher 4) weights live refinement and overlay placement.
- **Robust fitting** (`--robust`, launcher 5, port 8001) downweights landmarks with unusually large
  projection errors. Both servers share the same labels; save from one queue at a time.
- **Adaptive height** (`--adaptive`, launcher 6) shows a face height chip when a more compact template
  reduces tilt and improves landmark alignment. Stored CSV pitches are unchanged.
- `python -m manneko.eval.eval_renders --compare-weighted --compare-robust --compare-adaptive`
  evaluates the variants on Blender render sets; for batches use
  `python -m manneko.pose.estimate_pose --weighted` with a fresh output folder.

### v4 preview

The repo includes `data/pose_v4/results.csv` and `predictions.npz`. For live inference, download
`v4_step3000.pt` from the `pose-net-v4` GitHub release into `models/pose_net/` (keep `pose_net.pt`
for the default app). `launchers/7 - preview v4.bat` opens the browser on port 8004 with the live
checker; `MANNEKO_IMAGES` can point to an existing folder of 1024 px library images. Existing
launchers and the public build keep using pose_v2.

The 3,000-step checkpoint had the lowest mean rotation error on both the random drawings and the
held-out grid with the new fusion settings; the 1,000-step one scored slightly better over all human
reviews. These small sets informed the choice; validate on new labels before promotion. Difficult
crops get three extra quarter-turns: a replacement requires an isolated original prediction and
agreement between alternative views. The CSV records the chosen counterclockwise quarter turns and
nearest view gap (blank when no extra views were needed).

```powershell
python -m manneko.pose.pose_v4                  # build data/pose_v4 separately
python -m manneko.pose.pose_v4 --fusion-only    # reuse data/pose_v4/predictions.npz
python -m manneko.app --v4 --port 8004          # add --no-detector to browse only
python -m unittest tests.test_pose_v4
```

To compare on fresh labels, run `python -m manneko.pose.pose_data labels` and
`python -m manneko.pose.landmark_cache labels`, then `python -m manneko.eval.eval_fusion --v4`
(`--landmarks PATH` uses a separate labels.npz; grid evaluation also needs data/renders landmarks).

## Repository layout

```
manneko/              Python package (run modules with python -m manneko.<module>)
  app.py              local web server: reference browser, pose checker, label queues
  train_page.py       the review page (web/train.html) served from the local libraries
  export_portable.py  portable copies and merge-back
  pose/               landmark solver, pose network, fusion, crops and landmark caches
  eval/               accuracy on human labels and on Blender renders
  pipeline/           Danbooru library build, face detail, quality/aesthetic scoring
web/                  browser pages (browse.html, index.html, lightweight.html), three.js, head mesh
blender/              scripts run inside Blender: head renders, synthetic training set, head mesh export
launchers/            Windows double-click launchers
scripts/              shell scripts for batch renders; experiments/ holds one-off studies
tests/                regression tests
deploy/manneko/       public beta build (Cloudflare Worker + R2)
data/                 library tables and pose results (images are local only)
labels/               human labels, ratings and reviews
tools/                local tool installs (Blender, VRM models; not in git) and evaluation logs
docs/images/          screenshots for this README
DESIGN.md, PRODUCT.md design system and product notes
```

Paths moved on 2026-12-13; [MIGRATION.md](MIGRATION.md) maps old paths and commands to new ones.

## Data and model weights

In git: the code, launchers, `web/`, `labels/` (the .jsonl files plus `labels/images`, which the pose
labels point at), the small data tables (`final.csv`, `selection.csv`, `candidates.parquet`,
`pose_v2/` results, `aesthetic.csv` ...) and `tools/logs`.

Not in git (see `.gitignore`): images, thumbnails, crops, synthetic renders, both virtual
environments, Blender, the VRM samples and `models/`.

### Model weights

- `models/pose_net/pose_net.pt`: download it from the repo's `pose-net-v2` release.
- `models/pose_net/v4_step3000.pt`: from the `pose-net-v4` release (v4 preview only).
- `models/wd-convnext-tagger-v3`, `models/anime_aesthetic`, `models/waifu_scorer_v3`: download from
  Hugging Face (SmilingWolf/wd-convnext-tagger-v3, deepghs/anime_aesthetic
  swinv2pv3_v0_448_ls0.2_x, Eugeoter/waifu-scorer-v3).
- The anime face detector weights are read from `hf_cache/hub` with `HF_HUB_OFFLINE=1`.

### Building the library

The library comes from the Danbooru2024 SFW dataset (`deepghs/danbooru2024-sfw`):

```powershell
python -m manneko.pipeline.danbooru_pipeline filter --row-groups 1
python -m manneko.pipeline.danbooru_pipeline sample -n 500
python -m manneko.pipeline.danbooru_pipeline download
python -m manneko.pose.estimate_pose data/images -o data/pose --no-overlays
python -m manneko.pipeline.danbooru_pipeline select
```

`python -m manneko.pose.fit_template` refits the 3D template (`data/template_fitted.json`).

### HQ library

A separate, local-only library of high-quality faces (pixiv rankings and osu! backgrounds) with its
own labels. The joint pose model can learn from both libraries with `round --also data=labels`.
The libraries keep separate image folders, label logs and evaluation splits.

```powershell
python -m manneko.pipeline.pixiv_ranking crawl --start 2025-11-01 --end 2025-11-30   # ranking pages
python -m manneko.pipeline.pixiv_ranking download    # stages in data_hq/incoming; skips works already imported
python -m manneko.pipeline.hq import-pixiv           # --src to read another folder
python -m manneko.pipeline.hq import-osu --songs "<path to osu!\Songs>"
python -m manneko.pipeline.hq measure                # poses, crops, network, fusion
```

`python -m manneko.pipeline.pixiv_ranking report` prints the pixiv yield (osu! backgrounds left out)
and writes `data/pixiv/gallery.html`; start the `pixiv-gallery` server in `.claude/launch.json` and
open http://127.0.0.1:8020/data/pixiv/gallery.html.

Double-click `launchers/8 - review hq faces.bat` (port 8008, so it can run next to the regular
labeller). Label in this order: the random queue first, about 50 faces, which become the neutral
test set; then about 100 from the uncertain queue. Labels go to `labels_hq/labels.jsonl`.

```powershell
python -m manneko.pipeline.hq round                  # --force-train trains below the minimums
```

`round` prints the label counts (train, held-out unsure, random), trains a candidate, and compares
its mean rotation error with the current HQ model on the held-out unsure and random labels. It then
says whether the candidate was promoted to `models/pose_net/pose_net_hq.pt` and why. It promotes
only if it wins on unsure labels and is not more than 1 degree worse on random ones, with at least
20 held-out unsure and 30 random labels.

### Preview yaw calibration

See [Pose accuracy experiments and next steps](docs/pose-improvements.md) for the
recommended previews, results across all three libraries, and the blind labeling plan.

The joint model tends to turn partly facing heads too far sideways. The calibration fits one
coefficient on training labels, using the same confidence weights and duplicate exclusions as
the last round. It turns each prediction around the head's vertical axis before landmark fusion.
The adjustment fades near profiles and leaves straight-ahead predictions unchanged.

Use the same data and label directories as the training round. Each data directory needs
its library images and indexed label crops. The preview command reuses the library predictions
from the **same uncalibrated** `pose_net_hq` checkpoint. Older caches omit the checkpoint name.

```powershell
python -m manneko.pipeline.hq calibrate --also data=labels
python -m manneko.pose.fuse_pose --calibrated --data data_hq
python -m manneko.app --calibrated --data data_hq --labels labels_hq --turns --port 8013
```

This writes `models/pose_net/pose_net_hq_calibrated.pt` and `data_hq/pose_calibrated/results.csv`.
Keep this shared calibration for pixiv and osu!. The original model and tables stay active
without the preview flag. Refit and rebuild the previews after promoting new weights.

On 2026-12-17 the fit used 276 training faces. Mean rotation errors on the existing evaluation
split were as follows, in degrees. The browser columns include landmark fusion.

| Evaluation group | Faces | Network | Calibrated network | Browser | Preview |
|---|---:|---:|---:|---:|---:|
| Pixiv + osu! unsure | 37 | 7.81 | 6.88 | 7.79 | 6.95 |
| Pixiv + osu! random | 67 | 8.37 | 7.19 | 8.44 | 7.63 |
| Danbooru unsure | 28 | 10.09 | 9.43 | 10.45 | 9.90 |
| Danbooru random | 78 | 9.32 | 9.69 | 7.16 | 7.44 |
| All | 210 | 8.85 | 8.36 | 8.12 | 7.74 |

#### Pixiv and osu! preview with extra views

The Danbooru crop settings raised mean error on the 104 Pixiv and osu! evaluation faces
from 7.39° to 7.44°. The optional `hq-multi` preview uses the same shared calibration
and adds views only for heads tilted more than 25°. It tries one tighter crop and
two views rotated 15° either side of upright. Each view must agree with the original
rotation to within 20°. The calibrated single view still determines solver agreement
and confidence. No new weights are fitted.

Build the single-view preview above first. The following commands use the same indexed
library crops and write the new angles to `data_hq/pose_hq_multi/results.csv`.

```powershell
python -m manneko.pose.fuse_pose --calibrated hq-multi --data data_hq
python -m manneko.eval.eval_views --hq
python -m manneko.app --calibrated hq-multi --data data_hq --labels labels_hq --turns --no-detector --port 8016
```

The evaluation splits the results by the source in `data_hq/sources.csv`. Add
`--renders --render-data ../manneko-hq/data` to the evaluation command to include the
known-angle grid renders from a separate checkout. Omit `--no-detector` to use the live
estimator as well as the reference browser.

On 2026-12-17 the fused poses gave the following mean rotation errors before browser filtering.

| Evaluation group | Faces | Single view | Extra views | Within 10° |
|---|---:|---:|---:|---:|
| Pixiv | 32 | 7.886° | 7.865° | 23 → 24 |
| osu! | 72 | 7.163° | 7.073° | 55 → 57 |
| Both, unsure | 37 | 6.951° | 6.791° | 27 → 30 |
| Both, random | 67 | 7.626° | 7.607° | 51 → 51 |
| Both, total | 104 | 7.386° | 7.317° | 78 → 81 |

The 48 faces below the tilt threshold kept identical angles. On 436 known-angle renders,
network mean error went from 8.92° to 8.89° and from 10.85° to 10.66° after quarter turns.
These comparisons are exploratory. Several view combinations were tried on the same
faces, and a paired bootstrap interval for the overall gain includes zero.

#### Adaptive fusion for Pixiv and osu!

`hq-adaptive` reads the saved `hq-multi` table and `sources.csv`. It changes only rows where
the previous preview blended the network and landmarks. The landmark share of yaw and pitch
is capped at 25% on Pixiv and 12.5% on osu!. Roll retains an 80% cap because the eye line
is a useful cue. Each share scales linearly with the solver's fit score up to 80 out of
100. A score of zero leaves the network in control. Confidence and the original agreement
check stay fixed. Other sources keep their existing weights.

```powershell
python -m manneko.pose.fuse_pose --calibrated hq-adaptive --data data_hq
python -m manneko.eval.eval_views --adaptive
python -m manneko.app --calibrated hq-adaptive --data data_hq --labels labels_hq --turns --no-detector --port 8017
```

Rebuild this preview after updating `hq-multi`. The new table is saved to
`data_hq/pose_hq_adaptive/results.csv`. For live estimates, omit `--no-detector`. The
estimator uses the uploaded filename stem to look up the source by image ID and keeps
the previous blend for unknown IDs.

Mean rotation errors on the same 2026-12-17 faces, before browser filtering

| Group | Faces | HQ multi | Adaptive | Within 10° |
|---|---:|---:|---:|---:|
| Pixiv | 32 | 7.865° | 7.466° | 24 → 27 |
| osu! | 72 | 7.073° | 6.558° | 57 → 59 |
| Both, unsure | 37 | 6.791° | 6.641° | 30 → 30 |
| Both, random | 67 | 7.607° | 6.946° | 51 → 56 |
| Both, total | 104 | 7.317° | 6.838° | 81 → 86 |

The previous blend applied to only two unsure faces, both from osu!. Most of the gain
comes from random faces. Removing the three largest improvements leaves a 0.31° gain
overall. With independent 5° random shifts of the human targets, the average gain was
0.42° over 5,000 trials. These labels helped compare weighting rules. Check fresh labels
before drawing conclusions about the exact weights, especially for the smaller Pixiv set.

#### Danbooru calibration

Use the Danbooru data directory with the indexed label crops for fitting. For the browser,
use the directory containing the corresponding `pose_net/library.npz` and `final.csv`.

```powershell
python -m manneko.pipeline.hq calibrate --danbooru data=labels
python -m manneko.pose.fuse_pose --calibrated danbooru --data data
python -m manneko.app --calibrated danbooru --data data --labels labels --port 8014
```

This fits on Danbooru training faces only, excluding near-duplicates of either library's
evaluation images. The separate checkpoint `pose_net_danbooru_calibrated.pt` concentrates
the correction on more frontal poses. The solver agreement check, gap and confidence use
the raw network estimate. The final blend uses the calibrated angles. The preview table
lives in `data/pose_calibrated_danbooru/`. When exports differ by one pixel on a box edge,
this preview accepts a unique matching image and face number with all edges within one pixel.

The 2026-12-17 Danbooru fit used 134 training faces. Mean rotation errors below use the
same evaluation labels and compare the saved poses before browser visibility filters.

| Evaluation group | Faces | Shared network | Separate network | Shared fused | Separate fused |
|---|---:|---:|---:|---:|---:|
| Danbooru random | 78 | 9.69° | 9.30° | 7.44° | 7.09° |
| Danbooru unsure | 28 | 9.43° | 9.47° | 9.90° | 9.93° |
| Danbooru total | 106 | 9.62° | 9.34° | 8.09° | 7.84° |
| All, keeping pixiv and osu! unchanged | 210 | 8.36° | 8.22° | 7.74° | 7.62° |

These labels were used to compare several approaches. Confirm the result on fresh random faces
before a rollout, especially on Danbooru. For a less biased check, hide the predicted angle
until the reviewer has saved an independent estimate.

#### Danbooru preview with extra views

`danbooru-multi` reuses the Danbooru checkpoint and asks the network to read a wider crop.
For heads tilted more than 25° it also tries a tighter crop and a pass without automatic
straightening. The latter must improve agreement with its mirror. Only views within 20° of
the original estimate contribute to the rotation average. The original solver agreement,
mirror gap and confidence still control fusion. This costs extra inference time when
building the table or estimating a new face. Browsing uses the saved table.

After building the single-view Danbooru preview above, run

```powershell
python -m manneko.pose.fuse_pose --calibrated danbooru-multi --data data
python -m manneko.eval.eval_views --data data --labels labels --renders
python -m manneko.app --calibrated danbooru-multi --data data --labels labels --no-detector --port 8015
```

If the indexed crops and images live in another checkout, append
`--crops-data ../manneko-hq/data` to the first two commands and set
`$env:MANNEKO_IMAGES = (Resolve-Path ../manneko-hq/data/images).Path` for the browser.
The build checks the crop index against the prediction cache and writes
`data/pose_danbooru_multi/results.csv`. Omit `--renders` if the grid renders are unavailable.

Mean rotation error on the same 2026-12-17 faces, before browser filtering

| Group | Faces | Single-view network | Extra views | Single-view fused | Extra views fused | Fused within 10° |
|---|---:|---:|---:|---:|---:|---:|
| Danbooru unsure | 28 | 9.47° | 8.82° | 9.93° | 9.34° | 19 → 19 |
| Danbooru random | 78 | 9.30° | 9.20° | 7.09° | 7.06° | 63 → 63 |

The difficult group still gained 0.27° after removing its three largest improvements.
When each human target was independently rotated 5° around a random axis, the mean gain
over 5,000 trials was 0.56° on difficult faces and 0.03° on random ones. This checks
sensitivity to random error only. On 436 renders with known angles, network mean error
went from 8.97° to 8.89° and from 10.90° to 10.86° after quarter-turn rotations.
Several view choices were compared on these examples, so treat the gains as exploratory.

## Development

Run every command from the repo root.

| Environment | Used for |
|---|---|
| `.venv` (`requirements.txt`) | the app, launchers, tests, fusion (CPU) |
| `.venv-gpu` (`requirements-gpu.txt`) | crops, training, prediction, scoring, the public build |
| `tools/blender-5.2.5-windows-x64/` | Blender renders (portable install, not in git) |

### Tests

```powershell
.venv\Scripts\python.exe -m tests.test_synthetic    # solver sanity check, no detector
.venv\Scripts\python.exe -m unittest tests.test_pose_v4
.venv\Scripts\python.exe -m tests.test_portable     # needs the face detector; never writes real labels
```

### Retraining the pose network

Do not render and train at the same time: both need the 8 GB of GPU memory.

```bash
bash scripts/render_synth_all.sh ; bash scripts/render_synth2_all.sh
.venv-gpu/Scripts/python.exe -m manneko.pose.pose_data real    # also: labels, synth, synth --set synth2
.venv-gpu/Scripts/python.exe -m manneko.pose.pose_net train --name v3 --pseudo-axes yr
.venv-gpu/Scripts/python.exe -m manneko.eval.eval_fusion --name v3
# copy models/pose_net/v3.pt to models/pose_net/pose_net.pt, then
.venv-gpu/Scripts/python.exe -m manneko.pose.pose_net predict
.venv/Scripts/python.exe -m manneko.pose.fuse_pose
```

### Blender renders

```bash
python blender/render_all.py          # renders every model in models/, then runs eval_renders
tools/blender-5.2.5-windows-x64/blender.exe -b --python blender/render_heads.py -- --model character.vrm
tools/blender-5.2.5-windows-x64/blender.exe -b --factory-startup -P blender/export_head_mesh.py -- <headMesh.obj> web/models/anime_head.bin
```

### Quality scoring

`manneko/pipeline/quality_model.py` (style-aware quality from ratings) and
`manneko/pipeline/aesthetic_score.py` (off-the-shelf scorers) run in `.venv-gpu`; see their docstrings.

### Public beta

See [deploy/manneko/README.md](deploy/manneko/README.md).

## Portable copies

`python -m manneko.export_portable export <folder> [--zip]` makes a smaller, self-contained copy
(images shrunk to 1024 px, detector weights bundled, launchers written). To bring labels made in a
copy home, copy its `labels` folder plus `data/export_info.json` back and run, from the home project:

```powershell
python -m manneko.export_portable merge-back "<path to the copy>"
```

Quality and aspect ratings made in a copy store face boxes in the smaller images' pixels; merge-back
scales them back to the full-size images and keeps a `labels/*.before-merge-*` backup. Angles are
unaffected. A git clone of a copy works too (merge-back doesn't need its images); don't copy the
clone's data tables over the home folder's own.

## License and credits

<!-- TODO: license for the code; image licensing and attribution are still open (see PRODUCT.md) -->

- Library images: Danbooru (via `deepghs/danbooru2024-sfw`); each reference links to its post and artist.
- Pose network backbone: SmilingWolf/wd-convnext-tagger-v3 (Apache-2.0).
- Anime face detector: hysts/anime-face-detector.
- 3D rendering: three.js (MIT, `web/vendor/three/LICENSE`).
