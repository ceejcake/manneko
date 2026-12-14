# High-quality branch: pixiv + osu! faces with their own review queue and fine-tuned pose model

Date: 2026-12-14. Status: approved approach (separate fine-tuned model), awaiting design review.

## Intent

pixiv daily rankings proved to be a strong face source: 8,855 images gave 9,301 usable faces, 75% of
images, about the same at every rank band (1-500) and year (2022-2025). The user's osu! Songs folder
holds another 28,315 distinct beatmap backgrounds (median short side 1080 px), a lot of it the same
kind of art. The user wants this higher-quality material kept as its own track:

- its own library, separate from the Danbooru one;
- a review queue of the faces the model is least sure about;
- the user's corrections in that queue train a **separate pose model** fine-tuned for this kind of
  art ("its own branch"), so corrections actually change the angles this library shows.

## Goals

1. One HQ library folder (`data_hq/`) holding pixiv and osu! images, laid out like `data/` so the
   existing app, crops, prediction and fusion code can run on it with a folder option.
2. An osu! import that takes each beatmap's background (named in its .osu file), skips duplicates,
   tiny images and non-images.
3. The same measurement pipeline as Danbooru: solver poses, fitted-template poses, network
   predictions and fusion, so every HQ face gets the agreement-based 0-100 confidence.
4. An "unsure" review queue on the HQ library (the existing "uncertain" mode, lowest confidence
   first) whose labels go to `labels_hq/`, never mixed with `labels/`.
5. A branch model `models/pose_net/pose_net_hq.pt`, fine-tuned from the current `pose_net.pt` on
   renders + confident HQ faces (pseudo-labels, as now) + the user's HQ corrections (new: human
   labels as training data), with a fixed held-out share of corrections it never trains on.
6. A repeatable "round": train the branch, compare it with the base model on held-out HQ labels,
   and if it wins, re-predict and re-fuse the HQ library with it so the queue and browser update.

## Non-goals

- Changing the Danbooru library, `labels/`, `pose_net.pt`, or the public build. The branch is used
  only for `data_hq`.
- Publishing anything from `data_hq` or `labels_hq` (pixiv/osu! art is not ours to publish).
- Cross-source deduplication (an osu! background that is also a pixiv work) beyond exact-file
  duplicates; perceptual dedupe can come later.
- Using pixiv tags (e.g. 横顔 = profile) as weak labels. Worth trying later; not in v1.
- A new review UI. The existing queue screen is reused as is.

## Anti-goals (would make this a failure even if it runs)

- Any HQ label or HQ image leaking into `labels/`, the Danbooru training set, or `dist/`.
- Reporting branch accuracy on labels it trained on. Held-out labels must stay held out across
  rounds (same split every time).
- The branch silently replacing the base model for the HQ library when it is not better on held-out
  HQ labels.

## Where it runs (builder's call, recorded here)

The HQ track runs in the `C:\Users\ceejc\manneko` clone, which already has the pixiv images. What
training needs is only in the older `head-angle-ref` copy, so copy into the clone (all gitignored,
~2.5 GB; 401 GB free): `models/pose_net/pose_net.pt`, `models/wd-convnext-tagger-v3/`, and
`data/crops/synth*_*.npz`. Use `head-angle-ref\.venv-gpu` for GPU steps, as already done for poses.
`labels_hq/` is committed from the clone.

## Constraints (from the code as it is)

- The app serves one library per run (`--data`, default `data/`); keys are `<numeric id>_<face>` and
  queue faces need an all-digit file stem (app.py:646, /image/<id> at :489). HQ ids must be numeric
  and unique within `data_hq`.
- `LABEL_DIR` is hardwired to `ROOT/labels` (app.py:38). It needs a `--labels` option.
- Hardwired `ROOT/data` paths that need a `--data` option: `pose_net.py` (`DATA`, :42: load_real,
  load_human, predict output), `fuse_pose.py` (:34), `scan_detail.py` (`main(data=DATA)` exists, no
  CLI flag), `danbooru_pipeline select` (writes `final.csv`). `pose_data` and `landmark_cache`
  already take `--data`.
- Synthetic render crops (`data/crops/synth_*.npz`) stay in `data/`: HQ training must read renders
  from `data/` and real crops from `data_hq/`.
- `pose_net` currently never trains on human labels and blocks their images (`label_image_ids`,
  :286, reads `labels/labels.jsonl`). The branch keeps that rule for `labels/` and adds HQ labels as
  a training source for the train split only.
- `load_real` reads Danbooru `candidates.parquet` for profile tags; HQ has none (profile batch off).
- `pose_fitted` comes from `estimate_pose --template data/template_fitted.json`; the HQ library uses
  the same fitted template.
- GPU: 8 GB; training and Blender rendering never at the same time.

## Approaches considered

| Approach | Trade-off | Verdict |
|---|---|---|
| **A. Separate fine-tuned checkpoint** (`--init pose_net.pt`, HQ crops + HQ labels) | Reuses training code and `--init`; one extra .pt; the app picks the model per library | **Chosen** (user picked "own fine-tuned model") |
| B. One shared network with a second output head per domain | Shares learning both ways, but changes the model class, checkpoint format and every caller | Rejected: much larger change for v1 |
| C. Own queue and labels only, no model change | Cheapest; corrections only fix the faces reviewed | Rejected by the user |

## Design

### Layout

```
data_hq/
  images/<id>.jpg          pixiv: id = pixiv illust id; osu!: id = 9_000_000_000 + n
  sources.csv              id, source (pixiv|osu), url or beatmap path, artist/mapper, title, rank, year
  pose/ pose_fitted/ pose_net/ pose_v2/ crops/ final.csv face_detail.csv selection.csv
labels_hq/
  labels.jsonl  skipped.jsonl  quality.jsonl  aspects.jsonl  reference_reviews.jsonl  images/
  split.json               held-out rule + the base/branch scores of each round
models/pose_net/pose_net_hq.pt
```

pixiv ids stay below 1e9 for the foreseeable future; osu! ids start at 9e9 and come from a stable
manifest, so rerunning the import never renumbers. `data_hq/` and `labels_hq/images/` are gitignored;
`labels_hq/*.jsonl` and `split.json` are committed like `labels/`.

### New module `manneko/pipeline/hq.py`

Subcommands (all resumable, safe to rerun):

- `import-pixiv`: move `data/images_pixiv/*.jpg` into `data_hq/images/`, write pixiv rows of
  `sources.csv` from `data/pixiv/rankings.jsonl`. `pixiv_ranking download` gets an `--images` option
  and defaults to `data_hq/images` afterwards.
- `import-osu [--songs PATH]`: parse each `.osu` file's `[Events]` background line
  (`0,0,"file"`), keep jpg/png that exist, skip exact duplicates (content hash) and short side < 768,
  re-encode to JPEG with the long side capped at 1200 px (pixiv's size), assign ids from
  `data_hq/osu_manifest.csv` (hash -> id, beatmapset folder, mapper from .osu `Creator:`).
- `measure`: run, in order, on `data_hq`: `estimate_pose` -> `pose/`, `estimate_pose --template
  data/template_fitted.json` -> `pose_fitted/`, `select` -> `final.csv`, `scan_detail`,
  `pose_data real`, `pose_net predict --name <current HQ model>`, `fuse_pose` -> `pose_v2/`.
  Only new images are measured where the step supports it (estimate_pose does).
- `round [--steps N]`: crops for new HQ labels, train the branch, evaluate, promote or not, and if
  promoted re-run predict + fuse on `data_hq`. Prints a short before/after table.

### Review queue

Run `python -m manneko.app --data data_hq --labels labels_hq --net pose_net_hq` (new launcher
`launchers/8 - review hq faces.bat`). The existing "uncertain" mode (confidence < 60, lowest first)
is the unsure queue; "clear" and "hard" also work. `--net` picks the checkpoint for live estimates and
falls back to `pose_net` until a branch has been promoted. The "uncertain" queue orders by confidence
only (no artist balancing; unchanged in v1). `selection.csv` carries the pixiv user as `artist` (used by
"hard" mode); osu! images leave it blank, since the mapper usually did not draw the background.

### Near-duplicates (builder's call, recorded here)

Every HQ image gets a 64-bit perceptual hash (dHash) at import, stored in `sources.csv`. Import
skips an image whose hash is within Hamming distance 6 of one already in `data_hq` (popular osu!
songs reuse the same official art at different sizes; pixiv variants), so the queue never shows the
same picture twice.

### Held-out split

Group, not image: a label's split is decided once and recorded in `labels_hq/split.json`, keyed by
the label's image dHash. A new label whose image is within Hamming distance 8 of an already-assigned
image inherits that image's split; otherwise it is held out when `int(sha1[:8], 16) % 5 == 0` (one
fifth, using the `sha1` already stored on each label). Because assignments are append-only and never
recomputed, the split stays fixed across rounds and near-duplicates can never sit on both sides.
Training also blocks any HQ image within distance 8 of a held-out label image. `random`-mode HQ labels
are always held out as well (matching the Danbooru rule).

### Training the branch

`pose_net train --data data_hq --name pose_net_hq --init models/pose_net/<current HQ model>.pt
--labels labels_hq --human-weight W`:

- renders from `data/crops/synth_*.npz` (as now, held-out models excluded);
- pseudo-labels from `data_hq/pose_fitted` where solver confidence >= 70, yaw/roll only (as now);
- **new:** HQ train-split labels as a third batch stream: all three axes, geodesic loss, no
  eps/cap, weighted by `human_confidence / 10` (0.5 unrated) times `--human-weight` (default 2);
  a few per batch, sampled with replacement (there will be few of them);
- profile-tag batch off (no tags for HQ);
- the label images of `labels_hq` are blocked from the pseudo-label pool (same as now for `labels/`),
  so a corrected face is never also trained on its solver angle;
- default steps for a fine-tune round: fewer than from scratch (builder picks, e.g. 1500-2000).

### Promotion

Training writes the candidate to `models/pose_net/pose_net_hq_candidate.pt` (train saves at every
evaluation, so it must not write over the promoted model). Then evaluate the current HQ model
(`pose_net.pt`, or the last promoted `pose_net_hq.pt`) and the candidate, network output only (not the
fused angle), on:

1. HQ held-out labels (mean rotation error, share over 30 degrees);
2. Danbooru random labels (`labels/`, information only).

The named held-out render models in `pose_net.py` (`AvatarSample_C`, `Sendagaya_Shino`) do not exist
among the local render crops, so there is no render metric; the branch trains on all local renders,
as the base model did. `--pseudo-axes` and other base settings are read from the args saved in the
base checkpoint.

3. HQ random labels (the neutral set below; never trained on).

Promote (copy the candidate to `pose_net_hq.pt`, record scores in `split.json`) only if both hold:

- its mean error on HQ held-out (unsure-queue) labels is lower than the current HQ model's, and
- its mean error on HQ random labels is not worse than the current HQ model's by more than 1 degree.

With fewer than 20 held-out unsure labels or fewer than 30 random labels, train and report but do not
promote.

### Neutral test set (decided by the user)

The user labels about 50 HQ faces from the existing "random" queue mode on the HQ library (fixed
shuffle, so the set is the same every time). These are always held out. Because unsure-queue labels
are chosen by the current model's own uncertainty, they can flatter a branch that only fixes hard
cases; the random set checks the branch on typical HQ faces. Collect it before the first round. After promotion, `predict` + `fuse_pose` on `data_hq`, so the next unsure
queue reflects the new model.

### Bootstrapping

Round 0 = no branch: the HQ library is measured with `pose_net.pt`. The user labels ~50 random HQ
faces, then reviews the unsure queue; a first round is worth running at about 100 unsure labels
(about 20 held out). Rounds repeat as labels
accumulate.

## Left to the builder

- Exact fine-tune step count, learning rate, and human-batch size; whether to also lower `--min-conf`.
- How the `--data`/`--labels` plumbing is threaded (module constant vs argument), as long as the
  defaults keep today's behaviour byte-for-byte for `data/` and `labels/`.
- Whether `select` moves into a shared helper or `hq.py` calls it with a data path.
- Progress output, logging, and the launcher's wording.
- Tests: at least the held-out split rule, the osu! background parser, and that default paths are
  unchanged.
