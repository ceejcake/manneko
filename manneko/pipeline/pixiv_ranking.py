"""Pull well-liked illustrations from pixiv's daily ranking archive (a test of pixiv as a source).

pixiv keeps the top 500 of every past day as JSON. Rank already corrects for when a work was
posted, so it works as a quality signal without relying on pixiv's tags. Everything is slow on
purpose and resumable: stop it any time and run the same command again.

Images stay on this PC (data/images_pixiv is gitignored): many pixiv artists forbid reposting,
so nothing from here goes into the public build.

  python -m manneko.pipeline.pixiv_ranking crawl --start 2025-11-01 --end 2025-11-30
  python -m manneko.pipeline.pixiv_ranking download    # into data_hq/incoming
  python -m manneko.pipeline.hq import-pixiv           # filter, dedupe, move to data_hq/images
  python -m manneko.pose.estimate_pose data_hq/images -o data_hq/pose --no-overlays
  python -m manneko.pipeline.pixiv_ranking report      # yield + data/pixiv/gallery.html (pixiv works only;
                                                       # view at http://127.0.0.1:8020/data/pixiv/gallery.html)

Files (under --data, default data/):
  pixiv/rankings.jsonl   one line per ranking entry (a work appears once per day it ranked)
  pixiv/crawled.txt      ranking pages already fetched
  pixiv/works.csv        the works chosen for download, best rank first
  (download --images, default data_hq/incoming)/<id>.jpg  first page of each work, pixiv's 1200 px "master" size
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request
from datetime import date, timedelta
from pathlib import Path

from manneko import ROOT

UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0 Safari/537.36"
RANKING_URL = "https://www.pixiv.net/ranking.php?mode={mode}&content={content}&date={date}&p={page}&format=json"


# ---------------------------------------------------------------------------
# Polite HTTP: fixed delay with jitter, and long waits instead of giving up
# ---------------------------------------------------------------------------

class Throttle:
    def __init__(self, delay: float):
        self.delay, self.last = delay, 0.0

    def wait(self):
        gap = self.delay * random.uniform(0.8, 1.4) - (time.monotonic() - self.last)
        if gap > 0:
            time.sleep(gap)
        self.last = time.monotonic()


def fetch(url: str, referer: str, throttle: Throttle, max_wait: float = 1800) -> bytes | None:
    """GET with backoff. Rate limits and server errors wait (1 min doubling to max_wait) and retry
    forever; 404 returns None. Meant to be left running unattended."""
    backoff = 60.0
    while True:
        throttle.wait()
        req = urllib.request.Request(url, headers={"User-Agent": UA, "Referer": referer})
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            reason = f"HTTP {e.code}"
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            reason = str(getattr(e, "reason", e))
        print(f"  {reason} on {url[:90]}; waiting {backoff / 60:.0f} min", flush=True)
        time.sleep(backoff)
        backoff = min(max_wait, backoff * 2)


# ---------------------------------------------------------------------------
# crawl: ranking pages -> rankings.jsonl
# ---------------------------------------------------------------------------

KEEP_FIELDS = ("illust_id", "title", "tags", "url", "illust_type", "illust_page_count", "user_id", "user_name",
               "illust_content_type", "width", "height", "rank", "rating_count", "view_count",
               "illust_upload_timestamp", "is_masked")


def cmd_crawl(args):
    out = args.data / "pixiv"
    out.mkdir(parents=True, exist_ok=True)
    done_path, rows_path = out / "crawled.txt", out / "rankings.jsonl"
    done = set(done_path.read_text(encoding="utf-8").split()) if done_path.exists() else set()
    throttle = Throttle(args.delay)

    start, end = date.fromisoformat(args.start), date.fromisoformat(args.end)
    days = [end - timedelta(d) for d in range((end - start).days + 1)]  # newest first
    calls = 0
    for day in days:
        ds = day.strftime("%Y%m%d")
        for page in range(1, 11):  # 50 per page, 500 max
            key = f"{args.mode}/{args.content}/{ds}/{page}"
            if key in done:
                continue
            body = fetch(RANKING_URL.format(mode=args.mode, content=args.content, date=ds, page=page),
                         "https://www.pixiv.net/ranking.php", throttle)
            calls += 1
            data = json.loads(body) if body else {}
            if body and "contents" not in data:
                # pixiv answers {"error": ...} for dates it has no ranking for, and past the last page
                print(f"{ds} p{page}: {data.get('error', 'no contents')}")
            with open(rows_path, "a", encoding="utf-8") as fh:
                for c in data.get("contents", []):
                    row = {k: c.get(k) for k in KEEP_FIELDS}
                    row.update(date=ds, mode=args.mode, content=args.content)
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            with open(done_path, "a", encoding="utf-8") as fh:
                fh.write(key + "\n")
            done.add(key)
            n = len(data.get("contents", []))
            print(f"{ds} p{page}: {n} works  ({calls} calls this run)", flush=True)
            if not data.get("next"):
                # Last page: mark the rest done so a rerun doesn't ask again
                with open(done_path, "a", encoding="utf-8") as fh:
                    for rest in range(page + 1, 11):
                        fh.write(f"{args.mode}/{args.content}/{ds}/{rest}\n")
                break


# ---------------------------------------------------------------------------
# download: filter the ranked works, fetch first pages best-rank first
# ---------------------------------------------------------------------------

def load_works(data: Path) -> dict[int, dict]:
    """One entry per work: its best rank, how many days it ranked, and its latest counts."""
    works: dict[int, dict] = {}
    with open(data / "pixiv" / "rankings.jsonl", encoding="utf-8") as fh:
        for line in fh:
            r = json.loads(line)
            w = works.get(r["illust_id"])
            if w is None:
                works[r["illust_id"]] = {**r, "best_rank": r["rank"], "days": 1, "first_date": r["date"]}
                continue
            w["days"] += 1
            w["first_date"] = min(w["first_date"], r["date"])
            w["best_rank"] = min(w["best_rank"], r["rank"])
            if r["date"] > w["date"]:
                w.update(rating_count=r["rating_count"], view_count=r["view_count"], date=r["date"])
    return works


def skip_reason(w: dict, args) -> str | None:
    ct = w.get("illust_content_type") or {}
    if str(w["illust_type"]) != "0":
        return "manga or animation"
    # sexual=1 is pixiv's mildly suggestive tier (blurred when logged out, is_masked), like
    # Danbooru's "s" rating, which danbooru_pipeline also leaves out
    if ct.get("sexual") or ct.get("lo") or w.get("is_masked"):
        return "sensitive"
    if args.single_page and int(w["illust_page_count"]) > 1:
        return "multi-page"
    short, long = sorted((int(w["width"]), int(w["height"])))
    if short < args.min_short:
        return "too small"
    if long / max(1, short) > args.max_aspect:
        return "too long"
    if w["best_rank"] > args.max_rank:
        return "rank too low"
    if args.since and w["first_date"] < args.since.replace("-", ""):
        return "ranked before --since"
    return None


def master_url(thumb: str) -> str:
    # .../c/480x960/img-master/img/... -> .../img-master/img/... (1200 px on the long side)
    head, sep, tail = thumb.partition("/img-master/")
    return "https://i.pximg.net/img-master/" + tail if sep else thumb


def todo_works(keep: list[dict], img_dir: Path, hq: Path = ROOT / "data_hq") -> list[dict]:
    """The works still to fetch: not staged in img_dir, and not already handled by
    `hq import-pixiv` (moved to hq/images, listed in hq/sources.csv, or set aside in hq/duplicates)."""
    have = {p.stem for p in img_dir.glob("*.jpg")} if img_dir.is_dir() else set()
    if (hq / "images").is_dir():
        have |= {p.stem for p in (hq / "images").iterdir()}
    if (hq / "duplicates").is_dir():
        have |= {p.stem.split("_")[0] for p in (hq / "duplicates").iterdir()}
    if (hq / "sources.csv").exists():
        with open(hq / "sources.csv", newline="", encoding="utf-8") as fh:
            have |= {r["id"] for r in csv.DictReader(fh)}
    return [w for w in keep if str(w["illust_id"]) not in have]


def cmd_download(args):
    works = load_works(args.data)
    keep, reasons = [], {}
    for w in works.values():
        reason = skip_reason(w, args)
        if reason:
            reasons[reason] = reasons.get(reason, 0) + 1
        else:
            keep.append(w)
    keep.sort(key=lambda w: (w["best_rank"], -w["days"]))
    if args.limit:
        keep = keep[:args.limit]

    print(f"{len(works):,} distinct works ranked; {len(keep):,} to download")
    for reason, n in sorted(reasons.items(), key=lambda kv: -kv[1]):
        print(f"  skipped, {reason:20s} {n:>6,}")

    with open(args.data / "pixiv" / "works.csv", "w", newline="", encoding="utf-8") as fh:
        cols = ["id", "best_rank", "days", "date", "rating_count", "view_count", "pages", "width", "height",
                "user_id", "user_name", "title", "tags", "url"]
        wr = csv.DictWriter(fh, fieldnames=cols)
        wr.writeheader()
        for w in keep:
            wr.writerow({"id": w["illust_id"], "best_rank": w["best_rank"], "days": w["days"], "date": w["date"],
                         "rating_count": w["rating_count"], "view_count": w["view_count"],
                         "pages": w["illust_page_count"], "width": w["width"], "height": w["height"],
                         "user_id": w["user_id"], "user_name": w["user_name"], "title": w["title"],
                         "tags": " ".join(w["tags"] or []),
                         "url": f"https://www.pixiv.net/artworks/{w['illust_id']}"})

    img_dir = args.images
    img_dir.mkdir(parents=True, exist_ok=True)
    throttle = Throttle(args.delay)
    todo = todo_works(keep, img_dir, args.hq)
    print(f"{len(keep) - len(todo):,} already here, {len(todo):,} to fetch", flush=True)
    for i, w in enumerate(todo, 1):
        body = fetch(master_url(w["url"]), "https://www.pixiv.net/", throttle)
        if body is None:
            print(f"  {w['illust_id']}: gone (404)")
            continue
        tmp = img_dir / f"{w['illust_id']}.part"
        tmp.write_bytes(body)
        tmp.replace(img_dir / f"{w['illust_id']}.jpg")
        if i % 50 == 0 or i == len(todo):
            print(f"  {i:,}/{len(todo):,}", flush=True)


# ---------------------------------------------------------------------------
# report: how many usable faces, and a gallery to judge them by eye
# ---------------------------------------------------------------------------

def usable(r: dict, args) -> str | None:
    """Same thresholds as danbooru_pipeline select."""
    if r["yaw"] == "":
        return "no pose"
    if float(r["det_score"]) < args.min_face_score:
        return "low face score"
    if int(r["n_points"]) < args.min_points:
        return "few landmarks"
    if float(r["rel_error"]) > args.max_error:
        return "bad fit"
    if r["ambiguous"] == "True":
        return "ambiguous"
    return None


def cmd_report(args):
    pose_csv = args.pose / "results.csv"
    if not pose_csv.exists():
        sys.exit(f"{pose_csv} not found. Run: python -m manneko.pose.estimate_pose "
                 f"{args.images} -o {args.pose} --no-overlays")
    # From every ranking crawled, not works.csv: a later download with a tighter --max-rank
    # rewrites works.csv, and images already here would lose their rank and date
    meta = {str(i): {**w, "url": f"https://www.pixiv.net/artworks/{i}",
                     "year": w["first_date"][:4]}  # upload timestamps change when a work is edited
            for i, w in load_works(args.data).items()}
    # The HQ library also holds osu! backgrounds: count and show pixiv works only
    pixiv = set(meta)
    sources_csv = args.images.parent / "sources.csv"
    if sources_csv.exists():
        with open(sources_csv, newline="", encoding="utf-8") as fh:
            src = {r["id"]: r.get("source") for r in csv.DictReader(fh)}
        pixiv = (pixiv | {i for i, s in src.items() if s == "pixiv"}) - {i for i, s in src.items()
                                                                          if s != "pixiv"}
    processed_path = args.pose / "processed.txt"
    processed = {Path(p).stem for p in processed_path.read_text(encoding="utf-8").split()} \
        if processed_path.exists() else set()
    processed &= pixiv
    with open(pose_csv, encoding="utf-8") as fh:
        rows = {(r["image"], r["face"]): r for r in csv.DictReader(fh) if Path(r["image"]).stem in pixiv}

    faces_by_image: dict[str, list[dict]] = {}
    reasons: dict[str, int] = {}
    for r in rows.values():
        why = usable(r, args)
        if why:
            reasons[why] = reasons.get(why, 0) + 1
        else:
            faces_by_image.setdefault(Path(r["image"]).stem, []).append(r)

    n_img = len(processed) or len({Path(r["image"]).stem for r in rows.values()})
    n_faces = sum(len(v) for v in faces_by_image.values())
    print(f"Images measured: {n_img:,}   with a usable face: {len(faces_by_image):,} "
          f"({len(faces_by_image) / max(1, n_img):.0%})   usable faces: {n_faces:,}")
    for why, n in sorted(reasons.items(), key=lambda kv: -kv[1]):
        print(f"  dropped face, {why:15s} {n:>6,}")

    # Yield by rank band: does a lower rank mean fewer usable faces?
    bands = [(1, 50), (51, 100), (101, 200), (201, 300), (301, 500)]
    print("\nBy best rank:  images  usable  share")
    for lo, hi in bands:
        ids = [i for i, m in meta.items() if lo <= int(m["best_rank"]) <= hi and i in processed]
        ok = sum(1 for i in ids if i in faces_by_image)
        print(f"  {lo:>3}-{hi:<3}     {len(ids):>6,}  {ok:>6,}  {ok / max(1, len(ids)):>5.0%}")

    # Yield and face size by year posted: are older rankings still useful references?
    print("\nBy year:  images  usable  share  faces>=120px  faces>=220px")
    for year in sorted({m["year"] for i, m in meta.items() if i in processed}):
        ids = [i for i, m in meta.items() if m["year"] == year and i in processed]
        faces = [f for i in ids for f in faces_by_image.get(i, [])]
        sides = [min(x2 - x1, y2 - y1) for x1, y1, x2, y2 in
                 ((float(v) for v in f["bbox"].split()) for f in faces)]
        ok = sum(1 for i in ids if i in faces_by_image)
        print(f"  {year}  {len(ids):>7,}  {ok:>6,}  {ok / max(1, len(ids)):>5.0%}"
              f"  {sum(s >= 120 for s in sides) / max(1, len(sides)):>12.0%}"
              f"  {sum(s >= 220 for s in sides) / max(1, len(sides)):>12.0%}")

    # Gallery: kept images best rank first, face boxes drawn over them
    items = sorted(faces_by_image.items(), key=lambda kv: int(meta.get(kv[0], {}).get("best_rank", 999)))
    out = args.data / "pixiv" / "gallery.html"
    img_rel = Path(os.path.relpath(args.images.resolve(), out.parent.resolve())).as_posix()
    cards = []
    for img_id, faces in items:
        m = meta.get(img_id, {})
        boxes = []
        for f in faces:
            x1, y1, x2, y2 = (float(v) for v in f["bbox"].split())
            boxes.append(f'<rect x="{x1}" y="{y1}" width="{x2 - x1}" height="{y2 - y1}"/>'
                         f'<text x="{x1}" y="{y1 - 6}">{float(f["yaw"]):+.0f} / {float(f["pitch"]):+.0f}</text>')
        cards.append(
            f'<figure data-year="{m.get("year", "")}"><div class="w"><img src="{img_rel}/{img_id}.jpg" loading="lazy" '
            f'onload="this.nextElementSibling.setAttribute(\'viewBox\',\'0 0 \'+this.naturalWidth+\' \'+this.naturalHeight)">'
            f'<svg preserveAspectRatio="none">{"".join(boxes)}</svg></div>'
            f'<figcaption>#{m.get("best_rank", "?")} · {m.get("year", "")} · {html.escape(m.get("user_name") or "")} · '
            f'<a href="{m.get("url", "")}" target="_blank">pixiv</a></figcaption></figure>')
    page = f"""<!DOCTYPE html><meta charset="utf-8"><title>pixiv test: {len(items)} images</title>
<style>body{{font:13px system-ui;background:#1b1b1f;color:#ddd;margin:16px}}
main{{display:grid;grid-template-columns:repeat(auto-fill,minmax(260px,1fr));gap:12px}}
figure{{margin:0}}.w{{position:relative}}img{{width:100%;display:block}}
svg{{position:absolute;inset:0;width:100%;height:100%}}rect{{fill:none;stroke:#4cf;stroke-width:4}}
text{{fill:#4cf;font:bold 28px system-ui}}a{{color:#8bf}}</style>
<h1>pixiv daily rankings: {len(items):,} images with a usable face, best rank first</h1>
<p>Box label: yaw / pitch. Local only, not for the public build.
Year posted: <select onchange="for(const f of document.querySelectorAll('figure'))f.hidden=this.value&&f.dataset.year!==this.value">
<option value="">all</option>{"".join(f"<option>{y}</option>" for y in sorted({meta.get(i, {}).get("year", "") for i, _ in items}))}
</select></p><main>{"".join(cards)}</main>"""
    out.write_text(page, encoding="utf-8")
    print(f"\nGallery: {out.resolve()}")
    try:   # .claude/launch.json "pixiv-gallery" serves the repo root on port 8020
        print(f"  served at http://127.0.0.1:8020/{out.resolve().relative_to(ROOT).as_posix()}")
    except ValueError:
        pass


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=Path("data"))
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("crawl", help="fetch ranking pages for a date range")
    p.add_argument("--start", required=True, help="first day, YYYY-MM-DD")
    p.add_argument("--end", required=True, help="last day, YYYY-MM-DD")
    p.add_argument("--mode", default="daily", help="daily, weekly, monthly, rookie, original, male, female")
    p.add_argument("--content", default="illust")
    p.add_argument("--delay", type=float, default=4.0, help="seconds between requests")
    p.set_defaults(fn=cmd_crawl)

    p = sub.add_parser("download", help="filter ranked works and fetch their first page")
    p.add_argument("--max-rank", type=int, default=500, help="only works that reached this rank")
    p.add_argument("--min-short", type=int, default=768, help="minimum short side of the original")
    p.add_argument("--max-aspect", type=float, default=2.5)
    p.add_argument("--single-page", action="store_true", help="skip multi-page works")
    p.add_argument("--limit", type=int, default=0, help="only the N best-ranked works")
    p.add_argument("--since", help="only works that first ranked on or after this day, YYYY-MM-DD")
    p.add_argument("--delay", type=float, default=2.0, help="seconds between image requests")
    p.add_argument("--images", type=Path, default=ROOT / "data_hq" / "incoming",
                   help="staging folder for downloads (default data_hq/incoming); "
                        "`hq import-pixiv` filters and moves them into data_hq/images")
    p.add_argument("--hq", type=Path, default=ROOT / "data_hq",
                   help="HQ library: works already in its images/, sources.csv or duplicates/ are skipped")
    p.set_defaults(fn=cmd_download)

    p = sub.add_parser("report", help="usable-face yield and a gallery, after estimate_pose")
    p.add_argument("--min-face-score", type=float, default=0.7)
    p.add_argument("--min-points", type=int, default=9)
    p.add_argument("--max-error", type=float, default=0.15)
    p.add_argument("--images", type=Path, default=ROOT / "data_hq" / "images")
    p.add_argument("--pose", type=Path, default=ROOT / "data_hq" / "pose")
    p.set_defaults(fn=cmd_report)

    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
