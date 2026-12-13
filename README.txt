Head angle references: portable copy
====================================

Exported 2026-12-12 from C:\Users\ceejc\OneDrive\Desktop\face angle detector
Images: 30,371 (long side at most 1024 px). Labels at export: 65.

Setup (once)
  1. Install Python 3.13 or 3.12 from python.org (tick "Add python.exe to PATH").
  2. Double-click "1 - setup (run once).bat". It installs dependencies in .venv.
     Run setup again after moving the folder to a different PC.

Use
  "2 - label faces.bat"         pose checker + label queue (needs the face detector).
                                Without a GPU each image takes a second or two.
  "3 - browse references.bat"   reference browser only; starts instantly.
  The page opens at http://127.0.0.1:8000/

Bring your labels home
  Copy this whole folder back (or just its labels folder plus export_info.json),
  then on the home computer run:
      python export_portable.py merge-back "<path to this folder>"
  Quality and aspect ratings made here store face boxes in the smaller images' pixels;
  merge-back scales them back to the full-size images. Angles are unaffected.
  (merge-back from before 2026-12-12 evening copied them unscaled; the new one
  replaces such copies and keeps a labels/*.before-merge-* backup.)

GitHub copy (private repo ceejcake/manneko, added 2026-12-12; named head-angle-ref until the rename)
  The repo holds the code, launchers, web/, labels/ (the .jsonl files plus
  labels/images, which the pose labels point at), the small data tables
  (final.csv, selection.csv, candidates.parquet, pose_v2/ results, aesthetic.csv ...)
  and tools/logs. Not in git (see .gitignore): images, thumbs, crops, synthetic
  renders, both virtual environments, Blender, the VRM samples and models/.
  - models/pose_net/pose_net.pt: download it from the repo's "pose-net-v2" release
    and put it back at that path.
  - models/wd-convnext-tagger-v3, models/anime_aesthetic, models/waifu_scorer_v3:
    re-download from Hugging Face (SmilingWolf/wd-convnext-tagger-v3,
    deepghs/anime_aesthetic swinv2pv3_v0_448_ls0.2_x, Eugeoter/waifu-scorer-v3).
  - Face boxes in the ratings and tables here are in this copy's 1024 px images.
    On the computer with the full-size images, clone into a NEW folder and run, from
    the home project:  python export_portable.py merge-back "<the clone>"
    (with this version of export_portable.py; merge-back doesn't need the clone's
    images). Don't copy the clone's data tables over the home folder's own.

What's not included
  Debug overlays, thumbnails (rebuilt automatically), Blender renders, logs,
  data/template_fit (landmark cache in full-size pixels; fit_template.py rebuilds it).

Pose estimates and feedback
  The app uses data/template_fitted.json when present. The browser and queue
  read data/pose_v2/results.csv when it exists (solver + pose network, see the
  last section), otherwise data/pose_fitted/results.csv. Start app.py with
  --solver-only to go back to the landmark solver's angles.
  Other entries retain their original estimates. Run .venv/Scripts/python.exe
  app.py --original to compare. Offline detection uses the HF_HUB_CACHE and
  HF_HUB_OFFLINE settings in the labeling launcher.
  Run .venv/Scripts/python.exe eval_labels.py to compare templates on saved
  random labels. These edits start from predictions and can favor that model.
  Saving labels does not retrain the detector or rewrite the reference CSV.

Experimental confidence weighting
  Stop the other server before launching "4 - test weighted poses.bat".
  This weights live pose refinement and overlay placement. The usual launcher
  keeps equal weights. Neither changes existing reference angles.
  For independent validation on the original machine with data/renders, run
  python eval_renders.py --compare-weighted (regenerates each set's eval.csv).
  For batches use estimate_pose.py --weighted with a fresh output directory.

Experimental robust fitting
  "5 - test robust poses.bat" runs on port 8001. It downweights landmarks
  with unusually large projection errors. Both servers share the same labels
  and skips. Use only one queue for saving at a time.
  --robust works independently or together with --weighted in app.py and
  estimate_pose.py. Use eval_renders.py --compare-weighted --compare-robust
  to evaluate all variants on the original render sets.

Adaptive height and profiles
  Launcher 6 enables --adaptive for live estimates. A face height chip appears
  when a more compact template reduces tilt and improves landmark alignment.
  Launcher 2 keeps the rigid baseline. Stored CSV pitches are unchanged.
  The browser includes additional fitted 70-90 degree side views with at least
  six points, marked by landmark count. They are estimates, not verified poses.
  eval_renders.py --compare-adaptive compares both fits on rendered models.

Reference review
  Browser confidence ranks stored estimates using template fit, landmark count,
  ambiguity, disagreement with the 2D yaw estimate and face detection score.
  High starts at 80 and medium at 60. These are heuristic ranks, not probabilities.
  Face detail uses the short side of the visible crop, its share of image area,
  and edge strength at 128 px. Limited means under 120 px, 1.5% area or 10 edge
  units. High requires 220 px, 5% area and 14 units. These proxies can underrate
  soft styles and overrate noise. Run .venv/Scripts/python.exe scan_detail.py
  after replacing images or updating pose boxes, then reload the browser.
  Hide face and Restore face append to labels/reference_reviews.jsonl.
  Low-confidence queues omit hidden, skipped and labeled items. Review labels
  are recorded in labels/labels.jsonl and do not rewrite the stored angles.

Human review
  Open browse.html and select Start low-confidence review, or open a face
  and choose Review pose. Adjust the original orientation, even for mirrored
  search results. Enter saves. S skips in a queue. Use Edit review to revise.
  Clear, uncertain, hard and direct reviews can update browser matches when
  the face and image match. New corrections are appended to labels/labels.jsonl.
  The latest matching review wins. The CSV and detector weights are unchanged.
  Random test labels stay separate. Confidence continues to rate the baseline.
  Use Reviewed only and turn off Use corrected angles for comparison.

Quality reviews
  In a pose queue, 1 Good, 2 Acceptable and 3 Poor save independently of the
  pose. Enter saves the pose. S skips the pose and preserves the rating.
  In the browser, Rate quality only shuffles visible, measured, unrated faces
  across all angles. Rating advances, S defers, Left goes back. Clear removes
  the current rating. My rating filters your choices independently of the
  automatic detail estimate. Poor does not hide a face.
  Ratings are stored in labels/quality.jsonl. Latest timestamp wins.

Checker shortcuts
  [ and ] turn the image a quarter turn and rerun detection. Original restores
  the initial view. Labels use the original image coordinate system. Rotation
  in the browser viewer is for inspection only. Image files are never rotated.
  D dims the reference to 35% or restores brightness. L switches Sphere/Loomis.

My angle confidence
  Optional 1-10 rating saved with the pose. Shift + 1 through 9, Shift + 0
  for 10, or click the scale. Clear removes the rating on the next save.
  Stored as human_confidence in labels/labels.jsonl. Older records and missing
  values stay unrated. eval_labels.py reports both ordinary and weighted mean
  absolute error. Weight is rating / 10, with 0.5 for unrated examples.
  Use --reviews for development labels, separate from the random test set.
  Weighting does not change the saved angles or train the detector.

Quick removal
  X removes the current face from the visible library and future review queues.
  Undo remove restores the last removal in this tab. In the reference browser,
  Hidden only shows removed browser faces for later restoration. Removal leaves
  original images, quality ratings and pose labels intact.


Combined pose estimate (added 2026-12-12)
  Two estimators now feed the browser:
    solver    landmarks + 3D template (estimate_pose.py), as before.
    network   pose_net.py, a ConvNeXt that looks at the whole head crop. It
              starts from SmilingWolf/wd-convnext-tagger-v3 (Apache-2.0) and is
              trained on rendered 3D heads with exact angles, on real drawings
              where the solver is confident (yaw and roll only), and on
              Danbooru "profile" tags. Human labels are never trained on.
  pose_fusion.py combines them: within 20 degrees of each other they are
  blended; further apart, or when landmarks fail, the network is used. Their
  agreement drives the 0-100 confidence. Still a rank, not a probability.
  fuse_pose.py writes data/pose_v2/results.csv. It keeps every column of the
  solver table and adds conf, source, gap, reasons and both raw estimates.
  Nothing in data/pose, data/pose_fitted or data/final.csv is changed.

  Measured (tools/logs/eval_final.txt, rotation error in degrees):
    80 human labels            solver 14.4 mean, 13% over 30, 4 with no pose
                               combined 10.4 mean, 2% over 30, none missing
    faces you corrected (55)   solver 20.8 mean -> combined 12.7
    unseen 3D characters (207) solver 14.3 mean, 28 with no pose
                               combined 6.1 mean
    side views, yaw 70+ (29)   solver 25.1 mean, 9 with no pose -> 7.8
  Labels start from the solver's prediction, so they favour the solver; the
  real gain on drawings is probably larger than the label numbers show. On
  easy front-facing faces the two are about equal.
  Danbooru "profile" faces read as side views (yaw 60+): 23% before, 89% now.

  Known weak spot: pitch on real drawings. Short, big-eyed faces can still
  read as looking up when both estimators agree, so "from below" results are
  the least trustworthy. Looking-down and side-view results hold up well.
  More human labels on tilted heads are what would fix this.

  Rebuild (GPU environment, .venv-gpu; Blender is in tools/):
    bash tools/render_synth_all.sh ; bash tools/render_synth2_all.sh
    .venv-gpu/Scripts/python.exe pose_data.py real     (also: labels, synth,
                                                        synth --set synth2)
    .venv-gpu/Scripts/python.exe pose_net.py train --name v3 --pseudo-axes yr
    .venv-gpu/Scripts/python.exe eval_fusion.py --name v3
    copy models/pose_net/v3.pt to models/pose_net/pose_net.pt, then
    .venv-gpu/Scripts/python.exe pose_net.py predict
    .venv/Scripts/python.exe fuse_pose.py
  Do not render and train at the same time: both need the 8 GB of GPU memory.
  The live Pose checker (launcher 2) uses both estimators too. Predicted is
  their combination; chips show the solver's and the network's own angles,
  how far apart they are, and the confidence. A face whose landmarks fail
  now opens turned to the network's estimate instead of facing front. Saved
  labels record "estimator": "solver+network". Start app.py with --no-network
  for the solver alone. It needs timm (in requirements.txt; rerun setup on a
  PC that was set up before) and models/pose_net/pose_net.pt, and falls back
  to the solver alone when either is missing. About 0.2 s extra per face on CPU.

Practice (added 2026-12-12, web/practice.js)
  Kept in this browser only; there are no accounts yet.
  Opening a drawing marks it Opened. Sort > "New to me, most confident first"
  puts unopened, high-confidence drawings first. Practice > Hide drawings
  I've opened removes them. Save (or B) in the viewer keeps a drawing;
  Practice > Saved only shows that set. Start timed practice steps through
  the current results with a countdown: Space pauses, arrows move, Esc ends.

Straightened faces (added 2026-12-12, optional, off by default)
  A display aid, not part of the estimate. Range > "Straighten tilted faces"
  or the viewer's Straighten button turns grid crops and the viewer's image
  until the head sits upright. The quarter-turn buttons show the picture
  unstraightened. Stored angles, matching and "Ignore roll" are unaffected.
  It is exact for front views. A head that is both turned and tilted cannot be
  levelled by turning the picture alone, so its pitch will look a little
  different from its listed angle; that is why it is off unless asked for.
  The tilt used is the eye line's angle on screen, or the head's vertical
  axis in near side views. Straightened crops are cached next to the plain
  ones in data/thumbs (name ends in _t<degrees>).

  Separately, the pose network re-measures a head that leans 25 degrees or
  more after turning it upright (twice if it was far over) and adds the turn
  back. On renders turned 90 degrees its error fell from 50 to about 11
  degrees. Heads leaning less are measured as before. pose_net.predict's
  straighten=0 turns this off.

V4 local preview
  The repo includes data/pose_v4/results.csv and predictions.npz. For live
  inference, download v4_step3000.pt from the pose-net-v4 GitHub release
  and place it in models/pose_net/. Keep pose_net.pt for the original app.
  For browsing only, run python app.py --v4 --no-detector --port 8004.
  Both modes need the separate library images.
  "7 - preview v4.bat" opens the browser on port 8004 with the live checker
  enabled. It uses the local GPU environment and images when available and
  can reuse the portable copy on this PC. MANNEKO_IMAGES can point to an
  existing folder of 1024 px library images. Reviews share the usual labels.
  Existing launchers and the public build continue to use pose_v2.

  The preview uses models/pose_net/v4_step3000.pt. The 3,000-step checkpoint
  had the lowest mean rotation error on both the random drawings and the
  held-out grid with the new fusion settings. The 1,000-step checkpoint
  scored slightly better over all human reviews. These small sets informed
  the choice of parameters. Validate on new labels before promotion.

  With the GPU environment and training crops already in place:
    python pose_v4.py                 build data/pose_v4 separately
    python pose_v4.py --fusion-only   reuse data/pose_v4/predictions.npz
    python app.py --v4 --port 8004
    python test_pose_v4.py
  To compare on fresh labels, run pose_data.py labels and landmark_cache.py
  labels, then python eval_fusion.py --v4. Pass --landmarks PATH to use a
  separate labels.npz. Grid evaluation also needs data/renders landmarks.

  Difficult crops get three extra quarter-turns. A replacement requires
  an isolated original prediction and agreement between alternative views.
  The CSV records the chosen counterclockwise quarter turns and nearest
  view gap in degrees. A blank view gap means no extra views were needed.
  Fusion reduces landmark influence on profiles, large tilts, weak fits
  and disagreements. Confidence is a ranking for filtering and review.
  Start low-confidence review interleaves up, down, rolled, profile and
  other poses, excludes poor ratings and favors a mix of artists.
