# Repository reorganisation (2026-12-13)

The loose scripts at the top of the repo moved into folders. Python modules now live in the
`manneko` package and run with `python -m` **from the repo root**; nothing else about how they
behave changed. Data folders (`data/`, `labels/`, `models/`, `hf_cache/`, `web/`, `tools/` installs)
did not move.

## Commands

| Before | After |
|---|---|
| `python app.py [args]` | `python -m manneko.app [args]` |
| `python <module>.py [args]` | `python -m manneko.<package>.<module> [args]` (table below) |
| `python test_synthetic.py` | `python -m tests.test_synthetic` |
| `python test_portable.py` | `python -m tests.test_portable` |
| `python test_pose_v4.py` | `python -m unittest tests.test_pose_v4` |
| `blender -b --python render_synth.py -- ...` | `blender -b --python blender/render_synth.py -- ...` |
| `blender -b --python render_heads.py -- ...` | `blender -b --python blender/render_heads.py -- ...` |
| `blender ... -P tools/export_head_mesh.py -- ...` | `blender ... -P blender/export_head_mesh.py -- ...` |
| `python render_all.py` | `python blender/render_all.py` |
| `bash tools/render_synth_all.sh` | `bash scripts/render_synth_all.sh` |
| `bash tools/render_synth2_all.sh` | `bash scripts/render_synth2_all.sh` |
| `python tools/eval_straighten.py` (and `eval_straighten2.py`, `fusion_grid.py`) | `python scripts/experiments/eval_straighten.py` |
| double-click `N - ....bat` in the repo root | double-click `launchers/N - ....bat` |

Unchanged: `deploy/manneko/*` commands, `.claude/launch.json` configuration names
(`head-angle-site`, `aspects-check`), ports, flags and environment variables
(`MANNEKO_IMAGES`, `HF_HUB_CACHE`, `HF_HUB_OFFLINE`).

## Files

| Old path | New path | Run as |
|---|---|---|
| `app.py` | `manneko/app.py` | `python -m manneko.app` |
| `export_portable.py` | `manneko/export_portable.py` | `python -m manneko.export_portable` |
| `estimate_pose.py` | `manneko/pose/estimate_pose.py` | `python -m manneko.pose.estimate_pose` |
| `pose_net.py` | `manneko/pose/pose_net.py` | `python -m manneko.pose.pose_net` |
| `pose_data.py` | `manneko/pose/pose_data.py` | `python -m manneko.pose.pose_data` |
| `pose_fusion.py` | `manneko/pose/pose_fusion.py` | (library) |
| `pose_lab.py` | `manneko/pose/pose_lab.py` | (library) |
| `pose_v4.py` | `manneko/pose/pose_v4.py` | `python -m manneko.pose.pose_v4` |
| `fuse_pose.py` | `manneko/pose/fuse_pose.py` | `python -m manneko.pose.fuse_pose` |
| `landmark_cache.py` | `manneko/pose/landmark_cache.py` | `python -m manneko.pose.landmark_cache` |
| `fit_template.py` | `manneko/pose/fit_template.py` | `python -m manneko.pose.fit_template` |
| `eval_fusion.py` | `manneko/eval/eval_fusion.py` | `python -m manneko.eval.eval_fusion` |
| `eval_labels.py` | `manneko/eval/eval_labels.py` | `python -m manneko.eval.eval_labels` |
| `eval_renders.py` | `manneko/eval/eval_renders.py` | `python -m manneko.eval.eval_renders` |
| `danbooru_pipeline.py` | `manneko/pipeline/danbooru_pipeline.py` | `python -m manneko.pipeline.danbooru_pipeline` |
| `scan_detail.py` | `manneko/pipeline/scan_detail.py` | `python -m manneko.pipeline.scan_detail` |
| `aesthetic_score.py` | `manneko/pipeline/aesthetic_score.py` | `python -m manneko.pipeline.aesthetic_score` |
| `quality_model.py` | `manneko/pipeline/quality_model.py` | `python -m manneko.pipeline.quality_model` |
| `render_heads.py` | `blender/render_heads.py` | inside Blender (`--python`) |
| `render_synth.py` | `blender/render_synth.py` | inside Blender (`--python`) |
| `render_all.py` | `blender/render_all.py` | `python blender/render_all.py` |
| `tools/export_head_mesh.py` | `blender/export_head_mesh.py` | inside Blender (`-P`) |
| `test_portable.py` | `tests/test_portable.py` | `python -m tests.test_portable` |
| `test_pose_v4.py` | `tests/test_pose_v4.py` | `python -m unittest tests.test_pose_v4` |
| `test_synthetic.py` | `tests/test_synthetic.py` | `python -m tests.test_synthetic` |
| `1 - setup (run once).bat` ... `7 - preview v4.bat` | `launchers/` (same names) | double-click |
| `tools/render_synth_all.sh`, `tools/render_synth2_all.sh` | `scripts/` | `bash scripts/...` |
| `tools/eval_straighten.py`, `tools/eval_straighten2.py`, `tools/fusion_grid.py` | `scripts/experiments/` | `python scripts/experiments/...` |
| `export_info.json` | `data/export_info.json` | read by merge-back |
| `README.txt` | `README.md` | |

`DESIGN.md`, `PRODUCT.md`, `requirements*.txt`, `deploy/`, `web/`, `data/`, `labels/` and
`tools/logs/` stay where they were.

## In code

- Imports: `import estimate_pose as ep` becomes `from manneko.pose import estimate_pose as ep`, and so on
  for every module above.
- The repo root is `manneko.ROOT` (`from manneko import ROOT`) instead of each module's own
  `Path(__file__).parent`.
- `deploy/manneko/build.py` imports `manneko.app`.
- `merge-back` reads a copy's `data/export_info.json`, falling back to `export_info.json` at the top of
  copies exported before this change. New exports copy the `manneko/`, `blender/` and `tests/`
  folders and write their launchers into `launchers/`.
- `.gitattributes` keeps `.bat` and `.ps1` files CRLF and `.sh` files LF in every checkout.
