# Manneko public beta (hyoseong.dev/manneko)

The reference browser (`web/browse.html`) as a static site: a Cloudflare Worker serves the page
and data, and an R2 bucket named `manneko` holds the images. Only quality-filtered,
general-rated Danbooru images are included, and the dev tools are hidden.

## Updating the site

GitHub does not deploy anything: the build needs files that are not in git (`data/images`, the
pose results, `C:\twitter-likes\web`, `r2.env`). Publish from this PC:

1. Get the code you want live into this checkout. If you committed here, there's nothing to do.
   If you committed on another PC, run `git pull` here.
2. Optional: preview first. Run `powershell -ExecutionPolicy Bypass -File deploy\manneko\deploy.ps1 -DryRun`,
   then `.venv-gpu\Scripts\python.exe deploy\manneko\preview.py` and open
   http://localhost:8030/manneko/.
3. Publish: `powershell -ExecutionPolicy Bypass -File deploy\manneko\deploy.ps1`

`deploy.ps1` stops at the first failing step, so a failed build never reaches the live site.
Its steps:

1. `build.py` rebuilds `dist/manneko`: page, data, the scripts bundled into one minified file
   (`npx esbuild`, fetched on first use like wrangler), and any face crops whose box changed.
2. `upload_r2.py` uploads only new or changed images.
3. `npx wrangler deploy` publishes the page and data.
4. It fetches the live page and data and prints how many references are live.

Run all commands from the repo root (`C:\Users\ceejc\head-angle-ref`).

## What triggers what

| You changed | What updates |
|---|---|
| `web/` page, scripts, styles | Deploy only; nothing is uploaded |
| Angle labels, corrections, hidden faces | Deploy only (`api/refs.json` / `feedback.json`) |
| Face boxes or new references | Their face crops are remade and uploaded |
| Angles that change a head's tilt (new pose results, corrections) | Those face crops are remade straightened and uploaded |
| New or changed images in `C:\twitter-likes\web` (rerun `export_web.py`) | Those images are uploaded |
| New pose results (`data/final.csv`) or a retrained quality filter | The next model number (`pose model v2`, `quality filter v3`) is added to `model-versions.json` and shown under the logo. Commit that file after the deploy |

## Things to know

- **The build can fail on purpose.** It patches copies of a few lines in `browse.js`,
  `aspects.js` and `index.html` (see `PATCHES` in `build.py`). If a change in `web/` moves one
  of those lines, the build stops with "patch for ... no longer matches web/...". Update that patch to match
  the new code.
- **Caching.** The page refreshes within 5 minutes. Everything it loads (script, styles, data,
  fonts, head model) has `?v=<hash of the file>` in its address and is kept by browsers for good:
  a new deploy changes the addresses of the files that changed, and returning visitors download
  only those. Images and face crops are cached for up to a week, so a changed crop can take that
  long to show for returning visitors.
- **Face crops are WebP** (`thumb/<key>.webp`, quality 88: measured no worse than the JPEGs they
  replaced, at two thirds of the size). The `.jpg` crops uploaded before 2026-12-14 are no longer
  used; they can be deleted from the R2 bucket and from `dist/manneko/bucket/thumb`.
- **Removed references** disappear from the site, but their image files stay in R2. They're
  unreachable from the page; delete them in the R2 dashboard if one must be gone.
- **Credentials:** `r2.env` (gitignored) holds the R2 token. `npx wrangler login` stores
  wrangler's sign-in under `%USERPROFILE%\.wrangler`.

## Training from a phone (hyoseong.dev/manneko/train)

Keep / skip and angle review without this PC: the page works from a queue picked here ahead of
time, and keeps the answers in R2 until they are imported. Run from the repo root, like the deploy:

1. `.venv-gpu\Scripts\python.exe deploy\manneko\train_pack.py` picks the faces (1,200 Keep / skip,
   the way the keep-skip-all page picks them; 400 angle reviews from the pose checker's Review
   queue, each started from the v4 network's estimate: it needs `models/pose_net/v4_step3000.pt`
   from the `pose-net-v4` release, else the v2 angles stay, which read many turned heads as
   upright), uploads their crops to `train/img/` and the queue to `train/pack.json`.
   `--angles-only` keeps the current Keep / skip faces and picks only the angle faces again.
   The angle queue starts with 40 random pixiv + osu! faces (`--random`; imported as Random-mode
   labels, the test set `hq round` needs 30 of), then the low-confidence ones, pixiv + osu! first. Rerun it for a
   fresh queue once the model has been retrained; answers already given are kept and skipped.
2. Rate on the phone. Answers wait on the phone while it is offline and are sent when it can.
3. Back at the PC: `.venv-gpu\Scripts\python.exe deploy\manneko\train_import.py` (`--dry-run`
   first if you like) writes them into each library's `quality.jsonl`, `labels.jsonl` and
   `skipped.jsonl`. Then retrain the quality model.

The page itself is public, but its queue, images and answers need the training key: the Worker
secret `TRAIN_KEY` (`npx wrangler secret put TRAIN_KEY` in this folder; a copy is in `train.env`,
gitignored). The phone sends it once and gets a 90-day cookie. Changing the secret signs every
phone out.
