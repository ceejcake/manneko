"""Build the public beta of the reference browser (hyoseong.dev/manneko) as static files.

The local browser (app.py + web/browse.html) needs the Python server for its data, face
thumbnails and images. This writes everything it needs as plain files instead, for only the
references whose image passed the twitter-likes-sorter quality filter (web-manifest.json):

  dist/manneko/site/                 page, scripts, styles, data   -> Worker static assets
      index.html                     web/browse.html, dev tools hidden, noindex
      app.js                         browse.js, toolbar.js and everything they import (three.js
                                     included), bundled and minified by esbuild
      app.css                        browse.css + practice.css + the public overrides
      api/refs.json, api/feedback.json, fonts/, models/
  dist/manneko/bucket/thumb/<key>.webp  face crops for the grid    -> R2
  dist/manneko/upload-list.tsv       every R2 object: key, local file, content type
                                     (full views come straight from C:\\twitter-likes\\web\\full)

Everything index.html loads carries ?v=<hash of the file>, and worker.js lets browsers keep such
files for good: a returning visitor downloads only the page itself and whatever changed.

Never touches web/, data/ or labels/: the page files are patched copies. Needs Node (npx) for
esbuild, like the deploy itself does for wrangler. Images come from data/images, or from the
folder named in MANNEKO_IMAGES.

    .venv-gpu/Scripts/python.exe deploy/manneko/build.py
"""
from __future__ import annotations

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
           "aspects.js", "toolbar.js", "tag-filters.js", "filter-labels.js"]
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
    # Grid crops are pre-rendered upright-as-drawn; the viewer's Straighten still works (CSS).
    ("browse.js", '  const tilt = settings.straighten ? Math.round((r.mirrored ? -1 : 1) * tiltDeg(r)) : 0;\n'
                  '  return `/thumb/${r.key}.jpg${Math.abs(tilt) >= 3 ? `?tilt=${tilt}` : ""}`;',
                  '  return `thumb/${r.key}.webp`;'),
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
/* Grid crops are pre-rendered, so the grid can't straighten them; the viewer still can. */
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
    filt = (f"Quality filter v{model_version(versions, 'quality filter', f, today)} ({f['labels']:,} labels)"
            if f else "Quality filter (unversioned)")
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


def build_site(refs: list[dict], feedback: dict, info: list[str] | None = None) -> None:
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

    # Scripts: patched copies, each address they fetch given its version, then one bundle.
    texts = {name: (web / name).read_text(encoding="utf8") for name in SCRIPTS}
    page = (web / "browse.html").read_text(encoding="utf8")
    for name, old, new in PATCHES:
        if name == "index.html":
            page = replace_once(page, old, new, "browse.html")
        else:
            texts[name] = replace_once(texts[name], old, new, name)
    for name, rel in (("browse.js", "api/refs.json"), ("browse.js", "api/feedback.json"),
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
    page = replace_once(page, '<script type="module" src="train.js">', f'<script type="module" src="{app_js}">', "train.html")
    (SITE / "train" / "index.html").write_text(page, encoding="utf8")


def main() -> None:
    from manneko import app
    library = app.RefLibrary((ROOT / "data").resolve(), True)
    queue = app.LabelQueue((ROOT / "data").resolve(), app.LABEL_DIR, True)
    queue.library = library
    all_refs = library.refs()
    feedback = queue.feedback()
    hidden = set(feedback["hidden"])

    web_manifest = json.loads((WEB_EXPORT / "web-manifest.json").read_text(encoding="utf8"))
    web = web_manifest["images"]
    full = {int(e["id"].split("/")[1]): e for e in web if e["source"] == "danbooru"}

    refs, sizes, boxes = [], {}, {}
    for r in all_refs:
        if r["id"] not in full or r["key"] in hidden:
            continue
        # Left out of the public data: the local file name, empty fields (the page reads a
        # missing field as empty) and the post address the page can work out from the id.
        r = {k: v for k, v in r.items() if k != "file" and v is not None
             and not (k == "url" and v == f"https://danbooru.donmai.us/posts/{r['id']}")}
        if "qp" in r:
            r["qp"] = round(r["qp"], 2)   # quality model score: the page's Random order favours high ones
        boxes[r["key"]] = r.get("bbox")  # unscaled: what the face crop is cut from
        if r.get("bbox"):
            # Boxes are in data/images pixels (long side <= 1024); the full view is the
            # head-sized WebP, so scale them to it.
            if r["id"] not in sizes:
                p = library._image_path(r["id"], library._by_key[r["key"]]["file"])
                with Image.open(p) as im:
                    sizes[r["id"]] = full[r["id"]]["w"] / im.size[0]
            r["bbox"] = [round(v * sizes[r["id"]]) for v in r["bbox"]]
        refs.append(r)
    keys = {r["key"] for r in refs}
    public_feedback = {"edits": {k: v for k, v in feedback["edits"].items() if k in keys},
                       "hidden": [], "quality": {}, "human_confidence": {}, "reserved": []}
    info = build_info(web_manifest)
    build_site(refs, public_feedback, info)
    print(f"{len(refs):,} references from {len({r['id'] for r in refs}):,} images "
          f"(of {len(all_refs):,} local references); {len(public_feedback['edits']):,} hand-corrected angles")
    print(f"Under the logo: {' / '.join(info)}")

    (BUCKET / "thumb").mkdir(parents=True, exist_ok=True)
    # Face crops are kept between builds; one is remade when its face box changed since the
    # last build (thumb-boxes.json). Without that file, existing crops are taken as current.
    boxes_file = OUT / "thumb-boxes.json"
    old_boxes = json.loads(boxes_file.read_text(encoding="utf8")) if boxes_file.exists() else dict(boxes)

    def thumb(key: str) -> str | None:
        dst = BUCKET / "thumb" / f"{key}.webp"
        if not dst.exists() or old_boxes.get(key) != boxes[key]:
            crop = library.face_crop(key)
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
    boxes_file.write_text(json.dumps(boxes, separators=(",", ":")), encoding="utf8")

    lines = [f"img/{i}.webp\t{WEB_EXPORT / full[i]['full']}\timage/webp" for i in sorted({r['id'] for r in refs})]
    lines += [f"thumb/{k}.webp\t{BUCKET / 'thumb' / (k + '.webp')}\timage/webp" for k in sorted(keys)]
    (OUT / "upload-list.tsv").write_text("\n".join(lines) + "\n", encoding="utf8")
    size = sum(Path(l.split("\t")[1]).stat().st_size for l in lines) / 2**30
    print(f"R2 upload list: {len(lines):,} objects, {size:.2f} GB -> {OUT / 'upload-list.tsv'}")
    print(f"site: {sum(1 for p in SITE.rglob('*') if p.is_file())} files, "
          f"{sum(p.stat().st_size for p in SITE.rglob('*') if p.is_file()) / 2**20:.1f} MB")


if __name__ == "__main__":
    main()
