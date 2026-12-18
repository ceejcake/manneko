# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

**Primary: learners practicing head construction.** Art students and hobbyists who draw anime-style heads and are studying construction (the Loomis method, the sphere) and drilling hard angles. Their job is to pick an angle, especially one they find difficult, and study how real artists drew a head at that angle.

**Internal: the owner, as labeler.** The owner uses the review page (`web/train.html`) to check estimated poses, correct them, rate quality and save labels. This improves how far the reference angles can be trusted. It is a personal training tool and is not public for now.

## Product Purpose

The **Reference browser** (`web/browse.html`) is the product. A learner sets a head angle by dragging a 3D Loomis or sphere head, or by typing yaw, pitch and roll. The browser shows real anime artwork whose faces were measured at that angle, within an adjustable tolerance.

Success means a learner can reach any angle, including unusual ones like strong up-tilts and near-profiles, and find drawings at that angle that are clear enough to study, without searching image boards by hand.

The **review page** (`web/train.html`) and its label queues exist to make the browser's angles trustworthy. When the two compete for attention or effort, the browser wins.

## Positioning

References are real, finished anime illustrations indexed by an estimated 3D head angle (yaw, pitch, roll). They are not photos, not 3D mannequins and not tag search. The angle query is a head you can rotate, the same construction model the learner is drawing with, and the results can be filtered by how far the estimate can be trusted and how much facial detail the crop shows.

## Operating Context

- Runs locally. A Python stdlib HTTP server (`manneko/app.py`, run as `python -m manneko.app`) serves vanilla JS pages with three.js (`web/vendor/three`), started from numbered Windows `.bat` launchers in `launchers/`. Default port 8000, with experimental variants on 8001.
- `launchers/3 - browse references.bat` starts the browser, which starts instantly. Labeling happens on the review page (`/train.html`), opened from the browser's Dev tools.
- The folder is portable between machines. Labels made on one machine merge back into the original with `python -m manneko.export_portable merge-back`.
- The library is built by `manneko/pipeline/danbooru_pipeline.py` from the Danbooru2024 SFW dataset (`deepghs/danbooru2024-sfw`): filter, sample, download, estimate pose, select into `data/final.csv`.
- The learner's loop: set an angle → narrow by tolerance, confidence, detail, face size, rating or search (artist, character, series) → open a face in the viewer, zoom to the face, rotate the view → rate quality or hide the face.

## Capabilities and Constraints

- **Angle query:** drag the 3D head (Loomis or sphere), sliders and number inputs for yaw/pitch/roll, presets, per-axis tolerances, an option to ignore roll, and an option to include mirrored images. A yaw × pitch coverage map in 10° bins shows where references exist; clicking it jumps to that angle.
- **Trust signals:** pose confidence (high ≥ 80, medium ≥ 60) and reference quality (face detail: limited, medium or high) are **heuristic ranks, not probabilities**. The UI explains how they are calculated and must keep saying so honestly.
- **Human review:** corrected angles come from `labels/labels.jsonl`, where the latest matching review wins, and can replace stored estimates in the browser (the "Use corrected angles" toggle). Reviews never rewrite `data/final.csv` and never retrain the detector.
- **Curation:** quality ratings (Good, Acceptable, Poor) go in `labels/quality.jsonl`. Two per-aspect scores record how the art style affects a face as a reference: Construction (Readable, Partly, Unreadable: can you find the eye line, centre line, brow and jaw?) and Perspective (Turns, Partly, Front-on: do the features turn with the head, or are they drawn front-on? Stored as aspect "proportions"). They go in `labels/aspects.jsonl` and train `manneko/pipeline/quality_model.py`, a style-aware quality predictor that is not shown in the site yet. Hide and restore go in `labels/reference_reviews.jsonl`. Removing a face never deletes image files.
- **Keyboard-heavy labeling:** Enter saves, S skips, X removes, [ and ] rotate, D dims, L switches between Loomis and sphere, 1–3 rate quality, 4–6 score construction, 7–9 score perspective, and Shift+digit sets angle confidence.
- Side views from 70° to 90° are fitted estimates, not verified poses, and must be labeled that way.
- **Terminology:** yaw (positive means turned to image right), pitch (positive means looking up), roll (positive means tilted clockwise). Also: Loomis head, sphere, landmarks, template fit, prediction ghost, pose confidence, reference quality / face detail.
- **Dev-only controls:** the browser's curation and review controls (Reviews, Hidden only, My rating, quality ratings, Remove, the low-confidence review queue, Rate quality only) are development tools. They will not ship to learners on the public site. Exactly which of them, if any, remain for users is still undecided.
- **Name and hosting:** the product is called Manneko; the reference browser is titled "Manneko". The old pose checker page (`web/index.html`) was removed on 2026-12-17; its label queue lives on the review page. A public beta of the browser runs at hyoseong.dev/manneko (built by `deploy/manneko/`; see its README). It holds only quality-filtered, general-rated Danbooru images, with dev tools hidden. Image licensing and attribution beyond the Danbooru link and artist name are still unanswered.

## Evidence on Hand

- About 30,371 images in `data/images` (long side ≤ 1024 px). There are 25,025 references in `data/final.csv`.
- At export there were 65 labels and 9 skips (`data/export_info.json`). That is far too few to claim an accuracy figure.
- `manneko/eval/eval_labels.py` and `manneko/eval/eval_renders.py` compare pose variants on saved labels and on Blender renders. The renders are only on the original machine.
- Since 2026-12-12 the browser's angles come from two estimators combined (`data/pose_v2/results.csv`): the landmark solver and an image-based pose network. Pose confidence is now driven mainly by how closely the two agree. `README.md` ("Combined pose estimate") has the method and measurements; `tools/logs/eval_final.txt` has the raw numbers.
- Measured on 80 human labels and on rendered 3D characters the network never saw: side views and strong tilts improved a lot, easy front-facing faces are about the same. Up-tilt ("from below") results remain the least trustworthy, because short, big-eyed faces can read as looking up. These are internal measurements on small sets, not a publishable accuracy figure.
- Practice features (opened marks, a saved set, timed practice) live in `web/practice.js` and are stored per browser; there are no accounts.
- There are no user testimonials, published accuracy benchmarks, user counts or press. Future work must not invent any of them, or present confidence ranks as accuracy.

## Product Principles

1. **The reference is the point.** The artwork should dominate the browsing experience. Controls exist to get the learner to the right drawings fast and then step back.
2. **Query in the learner's own construction language.** Angles are set and shown on a Loomis or sphere head, the same mental model the learner is drawing with, not only as numbers.
3. **Honest about uncertainty.** Estimates, heuristics and corrections are always labeled as what they are. Never overstate how accurate the measurements are.
4. **Hard angles are where the value is.** Coverage of extreme up-tilts, down-tilts and near-profiles matters more than piling up front-facing shots. Show the learner where coverage is thin.
5. **Curation never destroys.** Hiding, rating and correcting are reversible and never touch the source images or stored estimates.
