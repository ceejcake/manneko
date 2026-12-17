# Pose accuracy experiments and next steps

**2026-12-17 · Local previews · 210 evaluation faces**

Use **`hq-adaptive` for Pixiv and osu!** and **`danbooru-multi` for Danbooru**.
Both start from the same trained `pose_net_hq` network. We fitted yaw corrections
and changed how predictions are combined. **Both were promoted on 2026-12-17**:
each is now its library's published table, `pose_v2/results.csv`, which the
browser and the public site read. The tables they replaced are kept beside them
as `results_before-danbooru-multi.csv` and `results_before-hq-adaptive.csv`.
The original weights are unchanged. Twitter keeps its v2 table.

**Blind repeats are in (45 faces, 2026-12-17).** Two labels of one face differ
by 9.9° on average, about as much as the models differ from a label, so single
labels cannot rank models that are within a degree or two of each other. The
previews' gain holds against the blind labels. See
[Repeat results](#repeat-results). **Next, check the frozen previews on fresh
random faces** before tuning more weights.

## Results to beat

Mean rotation error fell **from 8.12° to 7.26°**. The share within 10° went from
**150/210 (71.4%) to 168/210 (80.0%)**. These are the final angles after landmark
fusion, scored before browser visibility filters. Each face counts once. The metric
is the shortest 3D rotation between the estimated and labeled poses.

| Library | Faces | Original v2 | Shared yaw | Separate Danbooru yaw | Extra views | Final | Within 10°, original → final |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pixiv | 32 | 8.28° | 7.89° | 7.89° | 7.86° | **7.47°** | 22 → 27 |
| osu! | 72 | 8.18° | 7.16° | 7.16° | 7.07° | **6.56°** | 48 → 59 |
| Danbooru | 106 | 8.03° | 8.09° | 7.84° | 7.67° | **7.67°** | 80 → 82 |
| All | 210 | 8.12° | 7.74° | 7.62° | 7.49° | **7.26°** | 150 → 168 |

The final step applies adaptive fusion to Pixiv and osu! only. Danbooru's saved
multi-crop table remained byte-for-byte unchanged.

| Evaluation group | Faces | Original v2 | Final | Within 10°, original → final |
|---|---:|---:|---:|---:|
| Pixiv random | 24 | 7.65° | 6.54° | 17 → 22 |
| Pixiv difficult | 8 | 10.17° | 10.24° | 5 → 5 |
| osu! random | 43 | 8.88° | 7.17° | 27 → 34 |
| osu! difficult | 29 | 7.13° | 5.65° | 21 → 25 |
| Danbooru random | 78 | 7.16° | 7.06° | 62 → 63 |
| Danbooru difficult | 28 | 10.45° | 9.34° | 18 → 19 |

“Difficult” means the held-out unsure queue. The random queue better represents
ordinary browsing. The eight difficult Pixiv faces remain a weak spot. None used
landmark blending, so adjusting fusion alone cannot improve them.

## What changed and why

1. **Correct excessive yaw on partly turned faces.** Fit one coefficient in the
   head's own frame, weighted by human confidence. Exclude held-out and random
   labels and protect both libraries' evaluation images from near-duplicates.
   The shared fit used 276 training faces, strength 23.185 and taper power 6.
   Danbooru random error rose from 7.16° to 7.44° with this fit. A separate fit
   on 134 Danbooru training faces used strength 25.483 and power 12, concentrating
   the correction nearer frontal poses. These coefficients scale the correction
   according to head orientation. Danbooru uses the raw network estimate for agreement
   with the solver. Pixiv and osu! use the calibrated single view.
2. **Combine views conservatively.** The normal crop covers 87.5% of the stored
   crop width. Compare mirrored predictions, reject extra views more than 20°
   from the original reading, and average rotation matrices to handle wraparound.
   Keep the original agreement and mirror checks for confidence. This limits
   interference from neighboring faces.
   - **Danbooru** adds the full crop. Above 25° of tilt, add a 75% crop and try
     skipping automatic straightening. Accept that last view only if its mirror
     agreement improves. Difficult-face error fell from 9.93° to 9.34°.
   - **Pixiv and osu!** keep the original view up to 25° of tilt. Above that,
     add a 75% crop and two normal-size views rotated ±15° around estimated
     upright. Mean error moved from 7.39° to 7.32° across 104 faces.
3. **Adapt landmark weights by source and fit quality.** On accepted blends,
   multiply the maximum solver shares below by `min(solver_score / 80, 1)` for
   Pixiv and osu!. The network supplies the balance. The solver is especially
   useful for roll because the eyes usually give a reliable line. Keep the
   existing 20° agreement cutoff and confidence calculation.

| Source | Solver yaw | Solver pitch | Solver roll |
|---|---:|---:|---:|
| Pixiv, maximum | 25% | 25% | 80% |
| osu!, maximum | 12.5% | 12.5% | 80% |
| Danbooru, fixed when blended | 50% | 50% | 80% |

Adaptive fusion reused 23,721 blends from the saved HQ table without another
network pass. It improved random faces from 7.61° to 6.95° and difficult faces
from 6.79° to 6.64°. Only two difficult faces used a blend. The source comes
from `data_hq/sources.csv`. For live uploads the filename stem must match a
known image ID to use the source-specific weights. Unknown IDs keep the old blend.

### Experiments worth remembering

- Applying Danbooru's wider crop strategy to Pixiv and osu! raised error from
  7.39° to 7.44°. Applying the HQ strategy to Danbooru raised it from 7.67° to
  7.75°. Keep the two strategies separate.
- Adding ±15° rotations on tighter Danbooru crops improved the difficult median
  from 7.12° to 6.79°, but the difficult mean barely changed, random error rose
  from 7.065° to 7.077°, and the count within 10° stayed at 82/106.
- On 436 renders with known angles, the original HQ multi-view fusion averaged
  8.95°. Applying Pixiv weights gave 8.60° and osu! weights gave 8.64°. These
  are two evaluations of the same renders, independent of the human corrections.
- Across 5,000 trials with independent 5° random shifts of the human targets,
  the average adaptive fusion gain was 0.42° on HQ. The Danbooru multi-crop
  gain on difficult faces averaged 0.56°. This checks random labeling noise.
  Reviewer bias and the effect of seeing an initial estimate remain open questions.

The same evaluation faces helped select the settings, so these gains are
exploratory. The paired bootstrap interval for Pixiv's adaptive gain included
zero. Compare new settings on the same images, face IDs and crops, and report
both means and counts within 10°. Keep network-only scores separate from the
saved browser angles.

## Next steps, in order

- [x] **Try adaptive fusion per library.** Implemented as a separate preview.
- [x] **Measure repeatability.** Re-label 30–50 previously reviewed faces in
  shuffled order across all libraries, including random and difficult examples.
  Hide both the previous correction and the model pose until saving. Store the
  repeat separately to preserve the first label. Compare human-to-human and
  model-to-human rotation error on the same faces. Break out yaw, pitch and
  roll, especially pitch. Record confidence and allow “cannot tell.” Repeat
  disagreement estimates measurement noise. The achievable accuracy remains open.
  Done on 48 faces: see [Repeat results](#repeat-results). Still open from
  this step: confidence was set on only 11 repeats, so it could not be used.
- [ ] **Validate on fresh random faces.** Freeze the current profiles first.
  Keep new evaluation images and near-duplicates out of training. Compare
  against the saved baselines by library, with a separate difficult set that
  includes more Pixiv examples. Check large misses as well as mean error.
- [ ] **Expand synthetic training if errors remain systematic.** Vary 3D anime
  head proportions, perspective and rendering style. Include extreme pitch,
  sideways poses, hair, hands and accessories. Reserve unseen characters for
  testing and verify that improvements transfer to real drawings.
- [ ] **Estimate uncertainty per angle.** Start with disagreement across crops
  and mirrors, landmark fit and solver disagreement. Check whether predicted
  uncertainty tracks actual error for yaw, pitch and roll independently. Use
  that evidence to guide fusion and browser confidence filters.

## Blind repeats

Every pose correction on this PC now happens on one page, `train.html`: the page
behind `/manneko/train`, served by `manneko.app` from the local libraries. Its
header lists the queues: Low confidence, All detail, Hardest, Random and
**Blind repeat**. Review pose in the reference browser and Start labeling in the
checker open the same page.

The Blind repeat queue asks again for 48 of the 210 evaluation faces: 8 from each
library's random and difficult set, in one shuffled order across Pixiv, osu! and
Danbooru. All 8 difficult Pixiv faces are in it.

```powershell
& ..\head-angle-ref\.venv-gpu\Scripts\python.exe -m manneko.app --calibrated hq-adaptive --data data_hq --labels labels_hq --turns --no-detector --repeat-also data=labels --port 8018
```

Open [8018/train.html?queue=repeat](http://127.0.0.1:8018/train.html?queue=repeat).
The same server is the `blind-repeat` entry in `.claude/launch.json`. Use this
one for repeats: `--repeat-also` is what puts both libraries in one queue. The
page needs no detector or GPU.

- The face crop is cut the way `train_pack.py` cuts it, from the picture saved
  with the first label. The picture is turned upright using the roll of the
  estimate the first label started from, and the head starts facing front. That
  roll is all the page receives: no yaw, no pitch and no earlier label. Roll was
  changed by under 3° in 190 of the 206 evaluation labels that had an estimate,
  so it gives little away and saves the quarter turns.
- The first 5 repeats (2026-12-17) started from nothing, picture unturned. Each
  row says which it was (`start`: `frontal` or `roll`), and the score keeps the
  roll of the two kinds apart.
- **Save** (`Enter`) stores the pose with the optional 1–10 confidence.
  **Cannot tell** (`S`) records that instead. Only then does the page show the
  first label and how far the repeat is from it.
- Repeats go to `labels_hq/repeats.jsonl` and `labels/repeats.jsonl`. Each row
  carries the first label and the estimate that label started from.
  `labels.jsonl` is never written, and repeats do not count as labeled or
  skipped in the other queues.
- With a mouse and a wide window the picture sits beside the controls.
  Drag turns the head, `Shift`+drag or the wheel tilts it. Arrows, `Q` `E`,
  `[` `]`, `Shift`+digit, `Enter`, `S`, `R`, `H` and `Backspace` work as listed
  on the page. On a phone the page is as before.

Score them at any point:

```powershell
& ..\head-angle-ref\.venv-gpu\Scripts\python.exe -m manneko.eval.eval_repeats
```

It reports first label against repeat, then original v2 and the recommended
preview against the first label, the repeat and their midpoint, all on the same
faces. Each block gives mean, median, count within 10° and mean yaw, pitch and
roll differences, for all faces and by library and set. It ends with three
readings:

- the error a model with the true pose would still show against one label,
  taken as the repeat disagreement divided by √2. This assumes both labels carry
  the same independent noise.
- repeat disagreement for confidence 7–10 against 1–6.
- how far the first label and the blind repeat each sit from the estimate the
  first label started on. A first label much closer to it was pulled toward it.

Two limits to keep in mind when reading the result. First labels and repeats
use the same page, but most first labels were made on a phone by touch and the
repeats here are made with a mouse and keyboard. A frontal start can pull
yaw and pitch toward frontal, where the first labels were pulled toward the
model. Roll is not a blind measurement for repeats that started upright.
The 117 of 487 first labels that did not come from the phone were made in the
old checker, with a different overlay.

## Repeat results

**2026-12-17 · 48 faces asked · 45 with a pose · 3 cannot tell**

All three "cannot tell" answers were random-set faces (two Danbooru, one osu!).
Errors are mean rotation errors on the same 45 faces.

| Compared | All 45 | Random 21 | Difficult 24 | Within 10° |
|---|---:|---:|---:|---:|
| First label vs blind repeat | 9.92° | 7.75° | 11.81° | 27/45 |
| Original v2 vs first label | 7.48° | 8.61° | 6.49° | 33/45 |
| Original v2 vs blind repeat | 11.49° | 12.70° | 10.44° | 20/45 |
| Recommended preview vs first label | 6.46° | 7.05° | 5.95° | 37/45 |
| Recommended preview vs blind repeat | 9.51° | 10.13° | 8.96° | 28/45 |
| Recommended preview vs their midpoint | 6.64° | 7.53° | 5.87° | 35/45 |

Mean yaw, pitch and roll differences between the two labels were 6.2°, 5.1° and
2.6°. By library the two labels differed by 11.3° on Danbooru, 8.1° on osu! and
10.4° on Pixiv.

What the result supports:

- **The previews' gain holds on labels that never saw an estimate.** Against the
  blind repeats the recommended preview beats original v2 by 1.98° (paired
  bootstrap 95% interval 1.34° to 2.62°), better on 33 of 45 faces. Against
  the first labels the gain is 1.01° (0.32° to 1.70°).
- **Label noise is as large as model error.** The preview is closer to the
  blind repeat (9.51°) than the first label is (9.92°).
- **First labels were pulled toward their starting estimate.** They sit 7.2°
  from it; the blind repeats sit 12.7° from it (44 faces).

What it does not support: the blind repeat as the better label.

- **Blind repeats are turned less far.** Mean |yaw| is 14.1° against 18.4° for
  the first label, smaller on 35 of 45 faces. Starting from the front pulled
  yaw toward the front, so the repeat is biased as well as noisy.
- **A three-way split puts most of the disagreement on the repeat.** Taking the
  preview as a third reading, root-mean-square errors come out at 6.0° for the
  first label, 9.8° for the blind repeat and 5.6° for the preview. First labels
  share error with the model, so the first two are lower bounds and the repeat's
  is an upper bound.
- **Disagreement fell with practice.** The first 22 repeats differed by 11.4°,
  the last 23 by 8.5°. The first 6 also started unturned (12.9° against 9.5°
  for the 39 that started upright). Order and start are confounded.
- **Side views are where the labels disagree.** The 5 faces whose first label
  had |yaw| of 40° or more differed by 17.4°; the other 40 by 9.0°.

Consequences for the next steps: report every accuracy number against both a
label that started from an estimate and one that did not, when both exist.
Treat mean differences under about 1° on 210 faces as unresolved unless the
paired interval excludes zero. A cleaner noise estimate needs a second repeat
that starts from a neutral pose other than frontal, or from the estimate on half
the faces.

## Resume locally

Run from the repository root in PowerShell. The paths below match this machine.
The checkpoints, datasets, saved tables and running servers are local artifacts.
The links work while their corresponding servers are running.

| Preview | Browser | Saved table |
|---|---|---|
| Pixiv and osu! shared yaw | [8013](http://127.0.0.1:8013/browse.html) | `data_hq/pose_calibrated/results.csv` |
| Danbooru separate yaw | [8014](http://127.0.0.1:8014/browse.html) | `data/pose_calibrated_danbooru/results.csv` |
| **Danbooru recommended** | [8015](http://127.0.0.1:8015/browse.html) | `data/pose_danbooru_multi/results.csv` |
| Pixiv and osu! extra views | [8016](http://127.0.0.1:8016/browse.html) | `data_hq/pose_hq_multi/results.csv` |
| **Pixiv and osu! recommended** | [8017](http://127.0.0.1:8017/browse.html) | `data_hq/pose_hq_adaptive/results.csv` |

Start the recommended browsers in separate terminals. Omit `--no-detector` to
enable the live estimator. Keep the Danbooru image override in its own terminal.

```powershell
& ..\head-angle-ref\.venv-gpu\Scripts\python.exe -m manneko.app --calibrated hq-adaptive --data data_hq --labels labels_hq --turns --no-detector --port 8017
```

```powershell
$env:MANNEKO_IMAGES = (Resolve-Path ../manneko-hq/data/images).Path
& ..\head-angle-ref\.venv-gpu\Scripts\python.exe -m manneko.app --calibrated danbooru-multi --data data --labels labels --no-detector --port 8015
```

### Recheck the saved previews

```powershell
$python = '..\head-angle-ref\.venv-gpu\Scripts\python.exe'
& $python -m manneko.eval.eval_views --adaptive
& $python -m manneko.eval.eval_views --hq --renders --render-data ../manneko-hq/data
& $python -m manneko.eval.eval_views --data data --labels labels --crops-data ../manneko-hq/data --renders
& $python -m unittest discover -s tests
```

The adaptive command compares the two saved HQ tables. The render options
test network views. The separate render fusion experiment used cached landmarks
from `../head-angle-ref/data/renders`. The last test run passed 158 tests.

### Rebuild after a model change

Refresh each library's uncalibrated `pose_net/library.npz` from the same
`pose_net_hq` checkpoint first. Verify the crop indexes and label splits. The
commands below replace preview checkpoints and tables. Skip them when simply
reopening the browsers. The two calibration commands save
`models/pose_net/pose_net_hq_calibrated.pt` and
`models/pose_net/pose_net_danbooru_calibrated.pt`.

```powershell
$python = '..\head-angle-ref\.venv-gpu\Scripts\python.exe'
& $python -m manneko.pipeline.hq calibrate --also ../manneko-hq/data=labels
& $python -m manneko.pipeline.hq calibrate --danbooru ../manneko-hq/data=labels
& $python -m manneko.pose.fuse_pose --calibrated shared --data data_hq
& $python -m manneko.pose.fuse_pose --calibrated hq-multi --data data_hq
& $python -m manneko.pose.fuse_pose --calibrated hq-adaptive --data data_hq
& $python -m manneko.pose.fuse_pose --calibrated danbooru --data data
& $python -m manneko.pose.fuse_pose --calibrated danbooru-multi --data data --crops-data ../manneko-hq/data
```

### Publish a rebuilt preview

A run of `fuse_pose` without `--calibrated` writes the plain combination to
`pose_v2` again. After rebuilding, promote once more:

```powershell
& $python -m manneko.pose.fuse_pose --promote danbooru-multi --data data
& $python -m manneko.pose.fuse_pose --promote hq-adaptive --data data_hq
```

Promoting refuses a preview that does not list the same faces and columns as the
published table. The browser now also gives the table's angles to the 466
Danbooru faces whose box is one pixel off the table's; before, those kept the
older angles from `final.csv`. The live checker without `--calibrated` still
uses the plain `pose_net` estimate.

For implementation details see [calibration profiles](../manneko/pose/yaw_calibration.py),
[crop selection](../manneko/pose/pose_net.py), [fusion weights](../manneko/pose/pose_fusion.py),
[table generation](../manneko/pose/fuse_pose.py), [evaluation](../manneko/eval/eval_views.py),
[blind repeats](../manneko/pose/repeats.py) and their [scoring](../manneko/eval/eval_repeats.py),
the [local review page](../manneko/train_page.py),
and the [README](../README.md#preview-yaw-calibration).
