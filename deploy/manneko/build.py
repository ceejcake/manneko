"""Build the public beta of the reference browser (hyoseong.dev/manneko) as static files.

The local browser (app.py + web/browse.html) needs the Python server for its data, face
thumbnails and images. This writes everything it needs as plain files instead, for only the
references whose image passed the twitter-likes-sorter quality filter (web-manifest.json):

  dist/manneko/site/                 page, scripts, styles, data   -> Worker static assets
      index.html                     web/browse.html, dev tools hidden, noindex
      api/refs.json, api/feedback.json
  dist/manneko/bucket/thumb/<key>.jpg  face crops for the grid     -> R2
  dist/manneko/upload-list.tsv       every R2 object: key, local file, content type
                                     (full views come straight from C:\\twitter-likes\\web\\full)

Never touches web/, data/ or labels/: the page files are patched copies.

    .venv-gpu/Scripts/python.exe deploy/manneko/build.py
"""
from __future__ import annotations

import html
import json
import re
import shutil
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

PAGE_FILES = ["browse.js", "browse.css", "practice.css", "practice.js", "head.js", "orientation.js",
              "quality.js", "remove.js", "aspects.js", "toolbar.js", "tag-filters.js", "filter-labels.js"]
PAGE_DIRS = ["fonts", "vendor", "models"]

# Public-build patches: (file, old, new). Each old text must occur exactly once, so a change in
# web/ that moves one of these fails the build instead of shipping a half-patched page.
PATCHES = [
    ("browse.js", 'fetch("/api/feedback")', 'fetch("api/feedback.json")'),
    ("browse.js", 'fetch("/api/refs")', 'fetch("api/refs.json")'),
    # Grid crops are pre-rendered upright-as-drawn; the viewer's Straighten still works (CSS).
    ("browse.js", '  const tilt = settings.straighten ? Math.round((r.mirrored ? -1 : 1) * tiltDeg(r)) : 0;\n'
                  '  return `/thumb/${r.key}.jpg${Math.abs(tilt) >= 3 ? `?tilt=${tilt}` : ""}`;',
                  '  return `thumb/${r.key}.jpg`;'),
    ("browse.js", 'const url = `/image/${r.id}`;', 'const url = `img/${r.id}.webp`;'),
    # X removes a face from the library: a dev tool, and there is no server to save it.
    ("browse.js", 'if (e.key.toLowerCase() === "x" && !e.ctrlKey', 'if (false && e.key.toLowerCase() === "x" && !e.ctrlKey'),
    # Per-aspect ratings are a dev tool with no server here; don't ask the main site for them.
    ("aspects.js", 'loaded ??= fetch("/api/aspects").then(r => r.ok ? r.json() : {}).catch(() => ({}));',
                   'loaded ??= Promise.resolve({});'),
    ("index.html", '<link rel="stylesheet" href="practice.css">',
                   '<link rel="stylesheet" href="practice.css">\n  <link rel="stylesheet" href="public.css">'),
    ("index.html", '<meta name="viewport" content="width=device-width, initial-scale=1">',
                   '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
                   '  <meta name="robots" content="noindex">'),
]
PUBLIC_CSS = """/* Public build: the curation and review tools stay local (PRODUCT.md, "Dev-only controls"). */
.section.dev, .viewer-dev { display: none !important; }
/* Grid crops are pre-rendered, so the grid can't straighten them; the viewer still can. */
label.check:has(#straighten) { display: none !important; }
"""


def build_info(web_manifest: dict) -> list[str]:
    """The line under the logo: when the pose model last ran (data/final.csv) and which quality filter
    picked the images (filter-version.json from twitter-likes-sorter's export_references.py)."""
    pose = time.strftime("%Y-%m-%d", time.localtime((ROOT / "data" / "final.csv").stat().st_mtime))
    f = web_manifest.get("filter")
    filt = f"quality filter {f['trained']} ({f['labels']:,} labels)" if f else "quality filter (unversioned)"
    return [f"Beta · pose model {pose}", filt[0].upper() + filt[1:]]


def build_site(refs: list[dict], feedback: dict, info: list[str] | None = None) -> None:
    if SITE.exists():
        shutil.rmtree(SITE)
    (SITE / "api").mkdir(parents=True)
    shutil.copy(ROOT / "web/browse.html", SITE / "index.html")
    for f in PAGE_FILES:
        shutil.copy(ROOT / "web" / f, SITE / f)
    for d in PAGE_DIRS:
        shutil.copytree(ROOT / "web" / d, SITE / d)
    for name, old, new in PATCHES:
        p = SITE / name
        text = p.read_text(encoding="utf8")
        if text.count(old) != 1:
            sys.exit(f"patch for {name} no longer matches web/{name}: {old[:60]!r}")
        p.write_text(text.replace(old, new), encoding="utf8")
    if info:
        page = SITE / "index.html"
        old = '<p class="build-info" id="build-info" hidden></p>'
        text = page.read_text(encoding="utf8")
        if text.count(old) != 1:
            sys.exit(f"build info slot no longer matches web/browse.html: {old!r}")
        lines = "".join(f"<span>{html.escape(line)}</span>" for line in info)
        page.write_text(text.replace(old, f'<p class="build-info" id="build-info">{lines}</p>'), encoding="utf8")
    (SITE / "public.css").write_text(PUBLIC_CSS, encoding="utf8")
    (SITE / "api/refs.json").write_text(json.dumps({"source": "", "refs": refs, "hidden": []},
                                                   separators=(",", ":")), encoding="utf8")
    (SITE / "api/feedback.json").write_text(json.dumps(feedback, separators=(",", ":")), encoding="utf8")
    for p in SITE.rglob("*"):  # nothing local may leak into public files
        if p.suffix in (".js", ".json", ".html", ".css") and re.search(r"[A-Z]:\\\\|C:/Users", p.read_text(encoding="utf8")):
            sys.exit(f"{p} contains a local path")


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
        r = {k: v for k, v in r.items() if k != "file"}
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
        dst = BUCKET / "thumb" / f"{key}.jpg"
        if not dst.exists() or old_boxes.get(key) != boxes[key]:
            data = library.thumbnail(key, 0)
            if data is None:
                return key
            dst.write_bytes(data)
        return None

    with ThreadPoolExecutor(8) as ex:
        missing = [k for k in ex.map(thumb, sorted(keys)) if k]
    if missing:
        sys.exit(f"{len(missing)} thumbnails could not be made, e.g. {missing[:3]}")
    boxes_file.write_text(json.dumps(boxes, separators=(",", ":")), encoding="utf8")

    lines = [f"img/{i}.webp\t{WEB_EXPORT / full[i]['full']}\timage/webp" for i in sorted({r['id'] for r in refs})]
    lines += [f"thumb/{k}.jpg\t{BUCKET / 'thumb' / (k + '.jpg')}\timage/jpeg" for k in sorted(keys)]
    (OUT / "upload-list.tsv").write_text("\n".join(lines) + "\n", encoding="utf8")
    size = sum(Path(l.split("\t")[1]).stat().st_size for l in lines) / 2**30
    print(f"R2 upload list: {len(lines):,} objects, {size:.2f} GB -> {OUT / 'upload-list.tsv'}")
    print(f"site: {sum(1 for p in SITE.rglob('*') if p.is_file())} files, "
          f"{sum(p.stat().st_size for p in SITE.rglob('*') if p.is_file()) / 2**20:.1f} MB")


if __name__ == "__main__":
    main()
