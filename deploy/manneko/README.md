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

1. `build.py` rebuilds `dist/manneko`: page, scripts, data, and any face crops whose box changed.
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
| New or changed images in `C:\twitter-likes\web` (rerun `export_web.py`) | Those images are uploaded |

## Things to know

- **The build can fail on purpose.** It patches copies of a few lines in `browse.js`,
  `aspects.js` and `index.html` (see `PATCHES` in `build.py`). If a change in `web/` moves one
  of those lines, the build stops with "patch for ... no longer matches web/...". Update that patch to match
  the new code.
- **Caching.** The page and data refresh within 5 minutes. Images and face crops are cached for
  up to a week, so a changed crop can take that long to show for returning visitors.
- **Removed references** disappear from the site, but their image files stay in R2. They're
  unreachable from the page; delete them in the R2 dashboard if one must be gone.
- **Credentials:** `r2.env` (gitignored) holds the R2 token. `npx wrangler login` stores
  wrangler's sign-in under `%USERPROFILE%\.wrangler`.
