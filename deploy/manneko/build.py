"""Build the public beta of the reference browser (hyoseong.dev/manneko) as static files.

The local browser (app.py + web/browse.html) needs the Python server for its data, face
thumbnails and images. This writes everything it needs as plain files instead, for the faces of
every library (Danbooru, pixiv + osu!, Twitter) whose quality model score is at least QUALITY_CUT:

  dist/manneko/site/                 page, scripts, styles, data   -> Worker static assets
      index.html                     web/browse.html, dev tools hidden, noindex
      app.js                         browse.js, toolbar.js and everything they import (three.js
                                     included), bundled and minified by esbuild
      app.css                        browse.css + practice.css + the public overrides
      api/refs.json, api/feedback.json, fonts/, models/
  dist/manneko/bucket/thumb/<key>.webp  face crops for the grid    -> R2
  dist/manneko/bucket/img/<id>.webp     full views made here (make_view)  -> R2
  dist/manneko/upload-list.tsv       every R2 object: key, local file, content type
                                     (Danbooru full views twitter-likes-sorter already made, in
                                     C:\\twitter-likes\\web\\full, are used as they are)

Everything index.html loads carries ?v=<hash of the file>, and worker.js lets browsers keep such
files for good: a returning visitor downloads only the page itself and whatever changed.

Never touches web/, data/ or labels/: the page files are patched copies. Needs Node (npx) for
esbuild, like the deploy itself does for wrangler. Images come from data/images, or from the
folder named in MANNEKO_IMAGES.

    .venv-gpu/Scripts/python.exe deploy/manneko/build.py
"""
from __future__ import annotations

import csv
import hashlib
import html
import json
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
WEB_EXPORT = Path(r"C:\twitter-likes\web")   # twitter-likes-sorter tools/export_web.py
OUT = ROOT / "dist" / "manneko"
SITE, BUCKET = OUT / "site", OUT / "bucket"
VERSIONS = Path(__file__).with_name("model-versions.json")   # published model numbers (build_info)

SCRIPTS = ["browse.js", "practice.js", "head.js", "orientation.js", "quality.js", "remove.js",
           "aspects.js", "toolbar.js", "tag-filters.js", "filter-labels.js", "welcome.js", "tabs.js", "links.js", "board.js", "board-api.js", "report.js", "visitor-view.js", "tag-search.js"]
STYLES = ["browse.css", "practice.css"]
ENTRIES = ["browse.js", "toolbar.js"]        # the page's two <script type="module">, in order
THREE = "vendor/three/build/three.module.js"
PAGE_DIRS = ["fonts", "models", "brand"]
ESBUILD = "esbuild@0.25"
THUMB_QUALITY = 88   # WebP. Measured on 160 crops against the JPEG (quality 88) crops this replaces:
                     # PSNR 39.4 vs 38.4 dB and SSIM 0.987 vs 0.985, at 16.8 KB instead of 24.6 KB.

# Public-build patches: (file, old, new). Each old text must occur exactly once, so a change in
# web/ that moves one of these fails the build instead of shipping a half-patched page.
PATCHES = [
    ("browse.js", 'fetch("/api/feedback")', 'fetch("api/feedback.json")'),
    ("browse.js", 'fetch("/api/refs")', 'fetch("api/refs.json")'),
    ("tag-search.js", 'fetch("/api/tags")', 'fetch("api/tags.json")'),
    # Grid crops are pre-rendered straightened (thumb_tilt below): one crop per face, turned so
    # the head sits upright, as the local browser's Straighten does. The tilt in the address only
    # makes browsers and the Worker's cache fetch a crop again when its tilt changed.
    ("browse.js", '  const tilt = settings.straighten ? Math.round((r.mirrored ? -1 : 1) * tiltDeg(r)) : 0;\n'
                  '  return `/thumb/${r.key}.jpg${Math.abs(tilt) >= 3 ? `?tilt=${tilt}` : ""}`;',
                  '  const tilt = Math.round((r.mirrored ? -1 : 1) * tiltDeg(r));\n'
                  '  return `thumb/${r.key}.webp${Math.abs(tilt) >= 3 ? `?t=${tilt}` : ""}`;'),
    ("browse.js", 'const imageUrl = (r) => `/image/${r.id}`;', 'const imageUrl = (r) => `img/${r.id}.webp`;'),
    # X removes a face from the library: a dev tool, and there is no server to save it.
    ("browse.js", 'if (e.key.toLowerCase() === "x" && !e.ctrlKey', 'if (false && e.key.toLowerCase() === "x" && !e.ctrlKey'),
    # Per-aspect ratings are a dev tool with no server here; don't ask the main site for them.
    ("aspects.js", 'loaded ??= fetch("/api/aspects").then(r => r.ok ? r.json() : {}).catch(() => ({}));',
                   'loaded ??= Promise.resolve({});'),
    ("index.html", '<meta name="viewport" content="width=device-width, initial-scale=1">',
                   '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
                   '  <meta name="robots" content="noindex">'),
]
# The page as web/browse.html has it -> the public page: one stylesheet, one script, no import map.
PAGE_STYLES = '  <link rel="stylesheet" href="browse.css">\n  <link rel="stylesheet" href="practice.css">\n'
PAGE_SCRIPTS = '  <script type="module" src="browse.js"></script>\n  <script type="module" src="toolbar.js"></script>\n'
PAGE_IMPORTMAP = re.compile(r'  <script type="importmap">.*?</script>\n', re.S)
PUBLIC_CSS = """/* Public build: the curation and review tools stay local (PRODUCT.md, "Dev-only controls"). */
.section.dev, .viewer-dev { display: none !important; }
/* Grid crops are pre-rendered straightened, so the grid can't show them as drawn; the viewer's
   Straighten button still turns the full picture either way. */
label.check:has(#straighten) { display: none !important; }
"""


def model_version(registry: dict, kind: str, fingerprint: dict, today: str) -> int:
    """The number of the published model with this fingerprint; a model not seen before gets the next
    number and is added to the registry."""
    entries = registry.setdefault(kind, [])
    for e in entries:
        if all(e.get(k) == v for k, v in fingerprint.items()):
            return e["version"]
    version = max((e["version"] for e in entries), default=0) + 1
    entries.append({"version": version, "published": today, **fingerprint})
    return version


def build_info(web_manifest: dict, final_csv: Path = ROOT / "data" / "final.csv",
               registry: Path = VERSIONS, today: str | None = None,
               quality_pred: Path = ROOT / "data" / "quality_pred.csv",
               pose_table: Path = ROOT / "data" / "pose_v2" / "results.csv") -> list[str]:
    """The line under the logo: the pose model (its results: data/final.csv picks the faces,
    data/pose_v2/results.csv holds the angles the site shows), the quality filter
    that picked the images (filter-version.json from twitter-likes-sorter's export_references.py)
    and the quality model that orders them (data/quality_pred.csv, from `hq quality`), each by its
    number in model-versions.json. A new model gets the next number, recorded there."""
    today = today or time.strftime("%Y-%m-%d")
    before = registry.read_text(encoding="utf8")
    versions = json.loads(before)
    pose_print = {"final_csv_sha256": hashlib.sha256(final_csv.read_bytes()).hexdigest()}
    if pose_table and Path(pose_table).exists():
        pose_print["pose_table_sha256"] = hashlib.sha256(Path(pose_table).read_bytes()).hexdigest()
    pose = model_version(versions, "pose model", pose_print, today)
    f = web_manifest.get("filter")
    if not f:
        filt = "Quality filter (unversioned)"
    elif f.get("by") == "quality model":   # the quality model itself, at a cutoff (main)
        filt = f"Quality filter v{model_version(versions, 'quality filter', f, today)} (score {f['cutoff']:g}+)"
    else:   # twitter-likes-sorter's filter (web-manifest.json)
        filt = f"Quality filter v{model_version(versions, 'quality filter', f, today)} ({f['labels']:,} labels)"
    lines = [f"Beta · pose model v{pose}", filt]
    if quality_pred.exists():
        made = quality_pred.with_suffix(".json")
        ratings = json.loads(made.read_text(encoding="utf8"))["ratings"].get("overall") if made.exists() else None
        q = model_version(versions, "quality model",
                          {"quality_pred_sha256": hashlib.sha256(quality_pred.read_bytes()).hexdigest(),
                           "ratings": ratings}, today)
        lines.append(f"Quality model v{q}" + (f" ({ratings:,} ratings)" if ratings else ""))
    if versions != json.loads(before):
        registry.write_text(json.dumps(versions, indent=2) + "\n", encoding="utf8")
        print(f"New model version recorded in {registry.name}: commit it with this deploy.")
    return lines


def replace_once(text: str, old: str, new: str, where: str) -> str:
    """A change in web/ that moves a patched line stops the build instead of shipping half a page."""
    if text.count(old) != 1:
        sys.exit(f"patch for {where} no longer matches web/{where}: {old[:60]!r}")
    return text.replace(old, new)


def versioned(rel: str) -> str:
    """'app.js' -> 'app.js?v=1a2b3c4d5e': the address changes exactly when the file does, so
    worker.js can tell browsers to keep it for good."""
    return f"{rel}?v={hashlib.sha256((SITE / rel).read_bytes()).hexdigest()[:10]}"


def bundle(work: Path) -> None:
    """work/ holds the patched scripts; site/app.js becomes all of them in one minified file.
    Only the parts of three.js the page uses are kept."""
    (work / "app.js").write_text("".join(f'import "./{name}";\n' for name in ENTRIES), encoding="utf8")
    npx = shutil.which("npx")
    if not npx:
        sys.exit("npx not found: install Node.js (the deploy needs it for wrangler as well)")
    cmd = [npx, "--yes", ESBUILD, "app.js", "--bundle", "--minify", "--format=esm", "--target=es2022",
           f"--alias:three=./{THREE}", f"--outfile={SITE / 'app.js'}", "--log-level=warning"]
    if subprocess.run(cmd, cwd=work).returncode:
        sys.exit("esbuild could not bundle the page scripts")


def build_site(refs: list[dict], feedback: dict, info: list[str] | None = None, tags: dict | None = None) -> None:
    web, work = ROOT / "web", OUT / "bundle-src"
    for d in (SITE, work):
        if d.exists():
            shutil.rmtree(d)
    (SITE / "api").mkdir(parents=True)
    (work / THREE).parent.mkdir(parents=True)
    for d in PAGE_DIRS:
        shutil.copytree(web / d, SITE / d)
    (SITE / "api/refs.json").write_text(json.dumps({"source": "", "refs": refs, "hidden": []},
                                                   separators=(",", ":")), encoding="utf8")
    (SITE / "api/feedback.json").write_text(json.dumps(feedback, separators=(",", ":")), encoding="utf8")
    (SITE / "api/tags.json").write_text(json.dumps(tags or {"cut": 0, "tags": [], "kinds": "", "images": {}},
                                                   separators=(",", ":")), encoding="utf8")

    # Scripts: patched copies, each address they fetch given its version, then one bundle.
    texts = {name: (web / name).read_text(encoding="utf8") for name in SCRIPTS}
    page = (web / "browse.html").read_text(encoding="utf8")
    for name, old, new in PATCHES:
        if name == "index.html":
            page = replace_once(page, old, new, "browse.html")
        else:
            texts[name] = replace_once(texts[name], old, new, name)
    for name, rel in (("browse.js", "api/refs.json"), ("browse.js", "api/feedback.json"), ("tag-search.js", "api/tags.json"),
                      ("head.js", "models/anime_head.bin")):
        texts[name] = replace_once(texts[name], f'{rel}"', f'{versioned(rel)}"', name)
    for name, text in texts.items():
        (work / name).write_text(text, encoding="utf8")
    shutil.copy(web / THREE, work / THREE)
    bundle(work)
    shutil.rmtree(work)

    # Styles: one file; the fonts it names get their versions too.
    css = "\n".join((web / name).read_text(encoding="utf8") for name in STYLES) + "\n" + PUBLIC_CSS
    fonts = sorted(p.name for p in (SITE / "fonts").glob("*.woff2"))
    for font in fonts:
        css = replace_once(css, f'"fonts/{font}"', f'"{versioned("fonts/" + font)}"', "browse.css")
    # The welcome popup's tile is cut from the logo: the same versioned file the page loads.
    css = replace_once(css, '"brand/logo.webp"', f'"{versioned("brand/logo.webp")}"', "browse.css")
    (SITE / "app.css").write_text(css, encoding="utf8")

    # Page: the bundle and stylesheet instead of the separate files, and the data requested
    # while the script is still on its way (crossorigin makes the preload match fetch()).
    preloads = "".join(f'  <link rel="preload" href="{versioned(rel)}" as="fetch" crossorigin>\n'
                       for rel in ("api/refs.json", "api/feedback.json"))
    page = replace_once(page, PAGE_STYLES, f'  <link rel="stylesheet" href="{versioned("app.css")}">\n'
                        f'  <link rel="modulepreload" href="{versioned("app.js")}">\n{preloads}', "browse.html")
    page = replace_once(page, PAGE_SCRIPTS, f'  <script type="module" src="{versioned("app.js")}"></script>\n', "browse.html")
    page, n = PAGE_IMPORTMAP.subn("", page)
    if n != 1:
        sys.exit("the import map in web/browse.html no longer matches PAGE_IMPORTMAP")
    for font in fonts:
        if f'href="fonts/{font}"' in page:   # the two preloaded faces
            page = replace_once(page, f'href="fonts/{font}"', f'href="{versioned("fonts/" + font)}"', "browse.html")
    page = replace_once(page, 'src="brand/logo.webp"', f'src="{versioned("brand/logo.webp")}"', "browse.html")
    for icon in ("brand/favicon.png", "brand/apple-touch-icon.png"):
        page = replace_once(page, f'href="{icon}"', f'href="{versioned(icon)}"', "browse.html")
    if info:
        lines = "".join(f"<span>{html.escape(line)}</span>" for line in info)
        page = replace_once(page, '<p class="build-info" id="build-info" hidden></p>',
                            f'<p class="build-info" id="build-info">{lines}</p>', "browse.html")
    (SITE / "index.html").write_text(page, encoding="utf8")

    build_train()

    for p in SITE.rglob("*"):  # nothing local may leak into public files
        if p.suffix in (".js", ".json", ".html", ".css") and re.search(r"[A-Z]:\\\\|C:/Users", p.read_text(encoding="utf8")):
            sys.exit(f"{p} contains a local path")


def build_train() -> None:
    """site/train/: the phone training page (web/train.html + train.js and head.js, bundled). It holds
    no data: worker.js serves its queue, images and answers from R2 to a signed-in page only."""
    web, work = ROOT / "web", OUT / "train-src"
    if work.exists():
        shutil.rmtree(work)
    (work / THREE).parent.mkdir(parents=True)
    (SITE / "train").mkdir()
    shutil.copy(web / "train.js", work / "train.js")
    head = (web / "head.js").read_text(encoding="utf8")
    # The bundle is site/train/app.js; the head model stays in site/models.
    head = replace_once(head, '"./models/anime_head.bin"', f'"../{versioned("models/anime_head.bin")}"', "head.js")
    (work / "head.js").write_text(head, encoding="utf8")
    shutil.copy(web / THREE, work / THREE)
    npx = shutil.which("npx")
    if not npx:
        sys.exit("npx not found: install Node.js (the deploy needs it for wrangler as well)")
    cmd = [npx, "--yes", ESBUILD, "train.js", "--bundle", "--minify", "--format=esm", "--target=es2022",
           f"--alias:three=./{THREE}", f"--outfile={SITE / 'train' / 'app.js'}", "--log-level=warning"]
    if subprocess.run(cmd, cwd=work).returncode:
        sys.exit("esbuild could not bundle the training page")
    shutil.rmtree(work)

    page = (web / "train.html").read_text(encoding="utf8")
    for font in ("libre-franklin-latin.woff2", "archivo-narrow-latin.woff2"):
        page = replace_once(page, f'"fonts/{font}"', f'"../{versioned("fonts/" + font)}"', "train.html")
    page, n = re.subn(r'  <script type="importmap">.*?</script>\n', "", page, flags=re.S)
    if n != 1:
        sys.exit("the import map in web/train.html no longer matches")
    app_js = versioned("train/app.js").removeprefix("train/")
    page = replace_once(page, 'href="brand/favicon.png"', f'href="../{versioned("brand/favicon.png")}"', "train.html")
    page = replace_once(page, '<script type="module" src="train.js">', f'<script type="module" src="{app_js}">', "train.html")
    (SITE / "train" / "index.html").write_text(page, encoding="utf8")


# The public site: every library's faces whose quality model score is at least QUALITY_CUT (the
# line the Keep / skip queue is built around). Danbooru is this checkout's data/; pixiv + osu! and
# Twitter live in the main clone, outside git (as in train_pack.LIBRARIES).
QUALITY_CUT = 0.7
OTHER_LIBRARIES = [("hq", Path(r"C:\Users\ceejc\manneko\data_hq"), Path(r"C:\Users\ceejc\manneko\labels_hq")),
                   ("twitter", Path(r"C:\Users\ceejc\manneko\data_twitter"),
                    Path(r"C:\Users\ceejc\manneko\labels_twitter"))]
# Full views: twitter-likes-sorter's export where it made one (Danbooru), else made here from the
# best original there is: Danbooru originals fetched again (the library keeps 1024 px copies),
# osu! backgrounds in the osu! folder, Twitter likes; pixiv keeps its 1200 px library copy.
# The Haruka tagger's tag list (which tags are artists, characters, series): the model folder lives
# in the main clone, outside git.
HARUKA_DIRS = [ROOT / "models" / "haruka-tagger", Path(r"C:\Users\ceejc\manneko\models\haruka-tagger")]
DANBOORU_ORIGINALS = Path(r"C:\Users\ceejc\manneko\dist\originals\danbooru")
TWITTER_LIKES = Path(r"C:\twitter-likes\likes")
FULL_SIDE, HEAD_TARGET, FULL_QUALITY = 1600, 500, 82   # long side; kept larger (never upscaled) for small heads


def original_for(name: str, ref_id: int, source: dict | None) -> Path | None:
    """The full-size original of an image, or None to use the library copy."""
    if name == "danbooru":
        hits = sorted(DANBOORU_ORIGINALS.glob(f"{ref_id}.*")) if DANBOORU_ORIGINALS.exists() else []
        return hits[0] if hits else None
    if not source:
        return None
    if source.get("source") == "osu" and source.get("origin"):
        return Path(source["origin"])
    if source.get("source") == "twitter" and source.get("title"):
        return TWITTER_LIKES / source["title"]
    return None


def make_view(src: Path, lib_path: Path, dst: Path, head_lib_px: float) -> tuple[int, int]:
    """A full view like twitter-likes-sorter's: long side FULL_SIDE, or larger (up to the original)
    when the biggest head would come out under HEAD_TARGET. The original is used only if it has the
    library copy's shape, so the face boxes still line up; otherwise the library copy is."""
    with Image.open(lib_path) as lib_im:
        lib_w, lib_h = lib_im.size
    use = lib_path
    if src is not None and src.exists():
        try:
            with Image.open(src) as im:
                w, h = im.size
            if abs(w / h - lib_w / lib_h) <= 0.02 * lib_w / lib_h and w >= lib_w:
                use = src
        except OSError:
            pass
    if dst.exists() and dst.stat().st_mtime >= use.stat().st_mtime:
        with Image.open(dst) as im:
            return im.size
    with Image.open(use) as im:
        im.load()
        if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
            rgba = im.convert("RGBA")
            im = Image.new("RGB", rgba.size, (255, 255, 255))
            im.paste(rgba, mask=rgba.getchannel("A"))
        else:
            im = im.convert("RGB")
        head = head_lib_px * im.width / lib_w
        s = min(1.0, FULL_SIDE / max(im.size))
        if head * s < HEAD_TARGET:
            s = min(1.0, HEAD_TARGET / max(head, 1.0))
        if s < 1:
            im = im.resize((max(1, round(im.width * s)), max(1, round(im.height * s))), Image.LANCZOS)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".tmp")
        im.save(tmp, "WEBP", quality=FULL_QUALITY, method=4)
        tmp.replace(dst)
        return im.size


def thumb_tilt(ref: dict, edit: dict | None = None) -> int:
    """Degrees to turn a face's grid crop back so the head sits upright: the tilt of the angles
    the page shows for it (the hand-corrected ones where there are any), whole degrees, and 0
    under 3 degrees, where the local browser leaves a crop alone too."""
    from manneko import app
    pose = edit or ref
    tilt = round(app.head_tilt(pose["yaw"], pose["pitch"], pose["roll"]))
    return tilt if abs(tilt) >= 3 else 0


def site_tags(libs, refs) -> dict:
    """The tag index (haruka.tag_index) of the images on the site, from every library's Haruka tags."""
    from manneko.pipeline import haruka
    model = next((d for d in HARUKA_DIRS if (d / haruka.META).exists()), None)
    if model is None:
        sys.exit("The Haruka tag list is missing (models/haruka-tagger/" + haruka.META + "): the site's tags need it")
    ids = {r["id"] for r in refs}
    index = haruka.tag_index([(data, ids) for _, data, _ in libs], haruka.tag_categories(model))
    print(f"Tags: {len(index['tags']):,} for {len(index['images']):,} of {len(ids):,} images")
    return index


def main() -> None:
    from manneko import app
    libs = [("danbooru", (ROOT / "data").resolve(), app.LABEL_DIR)]
    libs += [(n, d, l) for n, d, l in OTHER_LIBRARIES if (d / "final.csv").exists()]
    ready = WEB_EXPORT / "full" / "danbooru"   # twitter-likes-sorter's Danbooru full views

    refs, boxes, owner, edits, total = [], {}, {}, {}, 0
    tilts = {}   # face key -> degrees its grid crop is turned back (thumb_tilt)
    views = {}   # image id -> (library, library image path, original or None, ready view or None, head px)
    per_lib = {}
    for name, data, labels in libs:
        library = app.RefLibrary(data, True)
        queue = app.LabelQueue(data, labels, True)
        queue.library = library
        all_refs = library.refs()
        total += len(all_refs)
        feedback = queue.feedback()
        hidden = set(feedback["hidden"])
        rows = {}
        if name != "danbooru":
            with open(data / "sources.csv", encoding="utf8") as fh:
                rows = {r["id"]: r for r in csv.DictReader(fh)}
        kept = [r for r in all_refs if r["key"] not in hidden and (r.get("qp") or 0) >= QUALITY_CUT]
        per_lib[name] = (len(kept), len({r["id"] for r in kept}))
        for r in kept:
            if r["id"] in views and views[r["id"]][0] is not library:
                sys.exit(f"image id {r['id']} is in two libraries: the public site needs ids unique")
            lib_path = library._image_path(r["id"], library._by_key[r["key"]]["file"])
            bbox = r.get("bbox") or [0, 0, 0, 0]
            head = max(bbox[2] - bbox[0], bbox[3] - bbox[1])
            if r["id"] not in views:
                done = ready / f"{r['id']}.webp" if name == "danbooru" else None
                views[r["id"]] = [library, lib_path, original_for(name, r["id"], rows.get(str(r["id"]))),
                                  done if done and done.exists() else None, head]
            else:
                views[r["id"]][4] = max(views[r["id"]][4], head)
            owner[r["key"]] = library
            refs.append(r)
        keys = {r["key"] for r in kept}
        edits.update({k: v for k, v in feedback["edits"].items() if k in keys})

    def view(item):
        ref_id, (library, lib_path, original, done, head) = item
        if done is not None:
            with Image.open(done) as im:
                size, path = im.size, done
        else:
            path = BUCKET / "img" / f"{ref_id}.webp"
            size = make_view(original, lib_path, path, head)
        with Image.open(lib_path) as im:
            return ref_id, path, size[0] / im.size[0]

    print(f"Full views for {len(views):,} images ({sum(1 for v in views.values() if v[3] is None):,} made here) ...",
          flush=True)
    with ThreadPoolExecutor(8) as ex:
        made = {i: (p, s) for i, p, s in ex.map(view, views.items())}

    public = []
    for r in refs:
        # Left out of the public data: the local file name, empty fields (the page reads a
        # missing field as empty) and the post address the page can work out from the id.
        r = {k: v for k, v in r.items() if k != "file" and v is not None
             and not (k == "url" and v == f"https://danbooru.donmai.us/posts/{r['id']}")}
        if "qp" in r:
            r["qp"] = round(r["qp"], 2)   # quality model score: the page's Random order favours high ones
        boxes[r["key"]] = r.get("bbox")  # unscaled: what the face crop is cut from
        tilts[r["key"]] = thumb_tilt(r, edits.get(r["key"]))
        if r.get("bbox"):
            # Boxes are in library image pixels; the full view is larger, so scale them to it.
            r["bbox"] = [round(v * made[r["id"]][1]) for v in r["bbox"]]
        public.append(r)
    refs = public
    keys = {r["key"] for r in refs}
    public_feedback = {"edits": edits, "hidden": [], "quality": {}, "human_confidence": {}, "reserved": []}
    info = build_info({"filter": quality_filter()})
    build_site(refs, public_feedback, info, site_tags(libs, refs))
    for name, (faces, images) in per_lib.items():
        print(f"  {name}: {faces:,} faces from {images:,} images")
    print(f"{len(refs):,} references from {len({r['id'] for r in refs}):,} images (of {total:,} local "
          f"references; quality model score >= {QUALITY_CUT}); {len(edits):,} hand-corrected angles")
    print(f"Under the logo: {' / '.join(info)}")

    (BUCKET / "thumb").mkdir(parents=True, exist_ok=True)
    # Face crops are kept between builds; one is remade when its face box or its tilt changed
    # since the last build (thumb-boxes.json: the box, then the tilt when there is one). Without
    # that file, existing crops are taken as current.
    cut = {k: (box + [tilts[k]] if box and tilts[k] else box) for k, box in boxes.items()}
    boxes_file = OUT / "thumb-boxes.json"
    old_boxes = json.loads(boxes_file.read_text(encoding="utf8")) if boxes_file.exists() else dict(cut)
    remade = sum(1 for k in keys if old_boxes.get(k) != cut[k])
    print(f"Face crops: {sum(1 for k in keys if tilts[k]):,} of {len(keys):,} straightened; {remade:,} to remake",
          flush=True)

    def thumb(key: str) -> str | None:
        dst = BUCKET / "thumb" / f"{key}.webp"
        if not dst.exists() or old_boxes.get(key) != cut[key]:
            crop = owner[key].face_crop(key, tilts[key])
            if crop is None:
                return key
            tmp = dst.with_suffix(".tmp")   # a build stopped half-way leaves no broken crop behind
            Image.fromarray(crop[:, :, ::-1]).save(tmp, "WEBP", quality=THUMB_QUALITY, method=6)
            tmp.replace(dst)
        return None

    with ThreadPoolExecutor(8) as ex:
        missing = [k for k in ex.map(thumb, sorted(keys)) if k]
    if missing:
        sys.exit(f"{len(missing)} thumbnails could not be made, e.g. {missing[:3]}")
    boxes_file.write_text(json.dumps(cut, separators=(",", ":")), encoding="utf8")

    lines = [f"img/{i}.webp\t{made[i][0]}\timage/webp" for i in sorted({r['id'] for r in refs})]
    lines += [f"thumb/{k}.webp\t{BUCKET / 'thumb' / (k + '.webp')}\timage/webp" for k in sorted(keys)]
    (OUT / "upload-list.tsv").write_text("\n".join(lines) + "\n", encoding="utf8")
    size = sum(Path(l.split("\t")[1]).stat().st_size for l in lines) / 2**30
    print(f"R2 upload list: {len(lines):,} objects, {size:.2f} GB -> {OUT / 'upload-list.tsv'}")
    print(f"site: {sum(1 for p in SITE.rglob('*') if p.is_file())} files, "
          f"{sum(p.stat().st_size for p in SITE.rglob('*') if p.is_file()) / 2**20:.1f} MB")


def quality_filter() -> dict:
    """What picked the public faces: the quality model (its ratings) at QUALITY_CUT."""
    made = ROOT / "data" / "quality_pred.json"
    ratings = json.loads(made.read_text(encoding="utf8"))["ratings"].get("overall") if made.exists() else None
    return {"by": "quality model", "cutoff": QUALITY_CUT, "ratings": ratings}


if __name__ == "__main__":
    main()
