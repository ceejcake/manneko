"""Build a small, diverse, pose-ready face subset of Danbooru2024 (deepghs/danbooru2024-sfw).

Nothing big is downloaded: step 1 streams only the needed metadata columns from
Hugging Face, and step 3 fetches only the images you selected.

Steps (everything goes into data/):
  1. filter    metadata -> data/candidates.parquet   hard rules: rating, size, tags
  2. sample    candidates -> data/selection.csv      diverse weighted sample with caps
  3. download  selection -> data/images/             only the chosen images
  4. (pose)    python -m manneko.pose.estimate_pose data/images -o data/pose --no-overlays
  5. select    pose results -> data/final.csv        keep confident faces + coverage report

Quick test run (~500 images):
  python -m manneko.pipeline.danbooru_pipeline filter --row-groups 1
  python -m manneko.pipeline.danbooru_pipeline sample -n 500
  python -m manneko.pipeline.danbooru_pipeline download
  python -m manneko.pose.estimate_pose data/images -o data/pose
  python -m manneko.pipeline.danbooru_pipeline select

Requires: pip install pyarrow cheesechaser
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

DATA = Path("data")
REPO_PATH = "datasets/deepghs/danbooru2024-sfw/metadata.parquet"

# ---------------------------------------------------------------------------
# Step 1 rules (hard filters). Tag names follow Danbooru; run `filter` and check
# the "never seen" warning in case a tag was renamed.
# ---------------------------------------------------------------------------

# g = general. The SFW set also has s = sensitive (swimsuits, cleavage...). Older posts are
# mostly rated s, so g-only skews toward newer art; add "s" if you need older styles.
ALLOWED_RATINGS = {"g"}
ALLOWED_EXTS = {"jpg", "jpeg", "png", "webp"}
MIN_SHORT_SIDE = 512                     # faces need pixels
MAX_ASPECT = 2.5                         # skip very long strips / panoramas
MIN_SCORE = 3                            # weak quality signal; raise for cleaner art

# A post must have every REQUIRE_ALL tag and at least one REQUIRE_ANY tag.
# Override from the command line: filter --require-all portrait --require-any 1girl,1boy
REQUIRE_ALL = {"portrait"}
REQUIRE_ANY = {"1girl", "1boy"}

EXCLUDE = {
    # not human
    "no_humans", "animal_focus", "furry", "furry_female", "furry_male",
    "pokemon_(creature)", "digimon_(creature)", "non-humanoid_robot", "mecha", "monster", "dragon",
    # not anime-style drawing
    "3d", "realistic", "photorealistic", "photo_(medium)", "cosplay", "pixel_art",
    # no usable face
    "faceless", "faceless_female", "faceless_male", "covered_face", "gas_mask",
    # layouts with many tiny faces / odd proportions
    "comic", "4koma", "multiple_views", "chibi",
    # other
    "ai-generated", "lowres",
}

# ---------------------------------------------------------------------------
# Step 2 preferences (soft weights) and diversity caps.
# ---------------------------------------------------------------------------

FRAMING_WEIGHTS = {"portrait": 3.0, "close-up": 3.0, "upper_body": 2.0, "cowboy_shot": 1.2, "full_body": 0.5}
# Angles that are rare in anime art get oversampled so the site has coverage.
ANGLE_WEIGHTS = {
    "from_side": 3.0, "profile": 3.0, "from_above": 3.0, "from_below": 3.0,
    "looking_back": 2.5, "looking_up": 2.0, "looking_down": 2.0, "dutch_angle": 2.0,
    "head_tilt": 1.5, "looking_to_the_side": 1.5,
}
SOLO_WEIGHT = 1.5
MAX_PER_ARTIST = 3                       # spreads the sample across many art styles
MAX_PER_CHARACTER = 20                   # stops popular characters dominating

# Popularity (measured by `filter` over ALL posts, not just candidates): how many posts a
# franchise / character got since POPULARITY_FROM_YEAR, i.e. what people are drawing lately.
POPULARITY_FROM_YEAR = 2022
POPULARITY_STRENGTH = 1.0                # 0 = off; 1 = the most popular get ~3x the weight
MAX_FRANCHISE_SHARE = 0.10               # no franchise gets more than 10% of the sample
UNBOOSTED_SHARE = 0.30                   # this share of picks ignores popularity (style variety)
NOT_A_FRANCHISE = {"original"}           # original characters: no boost, no franchise cap
# Named groups for --boost. The dataset ends in 2024, so newer games are under-counted.
FRANCHISE_GROUPS = {
    "hoyoverse": {"genshin_impact", "honkai:_star_rail", "honkai_(series)", "honkai_impact_3rd",
                  "zenless_zone_zero", "tears_of_themis"},
}

META_COLUMNS = ["id", "rating", "score", "fav_count", "image_width", "image_height", "file_ext", "is_deleted",
                "is_banned", "created_at", "tag_string", "tag_string_artist", "tag_string_character",
                "tag_string_copyright"]


def need(module: str):
    try:
        return __import__(module)
    except ImportError:
        sys.exit(f"Missing dependency '{module}'. Install with:  pip install pyarrow cheesechaser")


# ---------------------------------------------------------------------------
# 1. filter
# ---------------------------------------------------------------------------

def check_row(row: dict) -> str | None:
    """Return the reason a post is rejected, or None if it passes."""
    if row["rating"] not in ALLOWED_RATINGS:
        return "rating"
    if row["is_deleted"] or row["is_banned"]:
        return "deleted/banned"
    if (row["file_ext"] or "").lower() not in ALLOWED_EXTS:
        return "file type"
    w, h = row["image_width"] or 0, row["image_height"] or 0
    if min(w, h) < MIN_SHORT_SIDE:
        return "too small"
    if max(w, h) / max(1, min(w, h)) > MAX_ASPECT:
        return "aspect ratio"
    if (row["score"] or 0) < MIN_SCORE:
        return "low score"
    tags = set((row["tag_string"] or "").split())
    if not REQUIRE_ALL <= tags:
        return "missing required tag"
    if REQUIRE_ANY and not tags & REQUIRE_ANY:
        return "no person tag"
    if tags & EXCLUDE:
        return "excluded tag"
    return None


def cmd_filter(args):
    global REQUIRE_ALL, REQUIRE_ANY
    pa = need("pyarrow")
    import pyarrow.parquet as pq

    if args.require_all is not None:
        REQUIRE_ALL = {t for t in args.require_all.split(",") if t}
    if args.require_any is not None:
        REQUIRE_ANY = {t for t in args.require_any.split(",") if t}
    apply_without(args.without)
    print(f"Rules: {describe_rules()}")

    if args.local:
        source = open(args.local, "rb")
    else:
        from huggingface_hub import HfFileSystem
        source = HfFileSystem().open(REPO_PATH, "rb", block_size=16 * 1024 * 1024)

    DATA.mkdir(exist_ok=True)
    out_path = DATA / "candidates.parquet"
    reasons = Counter()
    exclude_hits = Counter()
    kept = 0
    total = 0
    writer = None
    start = time.time()
    recent_posts = 0
    copyright_pop = Counter()
    character_pop = Counter()

    with source:
        pf = pq.ParquetFile(source)
        n_groups = pf.metadata.num_row_groups
        groups = range(min(n_groups, args.row_groups) if args.row_groups else n_groups)
        print(f"metadata: {pf.metadata.num_rows:,} posts in {n_groups} row groups; reading {len(groups)}")

        for g in groups:
            print(f"  row group {g + 1}/{len(groups)}: downloading columns ...", flush=True)
            rows = pf.read_row_group(g, columns=META_COLUMNS).to_pylist()
            out = {k: [] for k in ("id", "score", "favs", "width", "height", "year", "artist", "characters",
                                   "copyrights", "tags")}
            for row in rows:
                total += 1
                year = int((row["created_at"] or "0")[:4] or 0)
                if year >= POPULARITY_FROM_YEAR:
                    recent_posts += 1
                    copyright_pop.update((row["tag_string_copyright"] or "").split())
                    character_pop.update((row["tag_string_character"] or "").split())
                reason = check_row(row)
                if reason:
                    reasons[reason] += 1
                    if reason == "excluded tag":
                        exclude_hits.update(set(row["tag_string"].split()) & EXCLUDE)
                    continue
                kept += 1
                out["id"].append(row["id"])
                out["score"].append(row["score"])
                out["favs"].append(row["fav_count"] or 0)
                out["width"].append(row["image_width"])
                out["height"].append(row["image_height"])
                out["year"].append(year)
                out["artist"].append(row["tag_string_artist"] or "")
                out["characters"].append(row["tag_string_character"] or "")
                out["copyrights"].append(row["tag_string_copyright"] or "")
                out["tags"].append(row["tag_string"])
            table = pa.table(out)
            if writer is None:
                writer = pq.ParquetWriter(out_path, table.schema, compression="zstd")
            writer.write_table(table)
            print(f"    kept {kept:,} / {total:,} so far ({time.time() - start:.0f}s)", flush=True)

    if writer:
        writer.close()

    pop_path = DATA / "popularity.json"
    pop_path.write_text(json.dumps({
        "from_year": POPULARITY_FROM_YEAR,
        "posts": recent_posts,
        "copyright": {k: v for k, v in copyright_pop.most_common() if v >= 20},
        "character": {k: v for k, v in character_pop.most_common() if v >= 20},
    }), encoding="utf-8")

    print(f"\nKept {kept:,} of {total:,} posts ({kept / max(1, total):.1%}) -> {out_path}")
    print(f"Popularity from {recent_posts:,} posts since {POPULARITY_FROM_YEAR} -> {pop_path}")
    print("  top franchises: " + ", ".join(
        f"{k} {v / max(1, recent_posts):.1%}" for k, v in copyright_pop.most_common(12) if k not in NOT_A_FRANCHISE))
    print("\nRejected because:")
    for reason, n in reasons.most_common():
        print(f"  {reason:16s} {n:>10,}")
    print("\nExcluded-tag hits (a post can hit several):")
    for tag, n in exclude_hits.most_common():
        print(f"  {tag:24s} {n:>8,}")
    unseen = sorted(EXCLUDE - set(exclude_hits))
    if unseen:
        print(f"\nNever seen (renamed tag, or just rare in this slice): {', '.join(unseen)}")


# ---------------------------------------------------------------------------
# 2. sample
# ---------------------------------------------------------------------------

def post_weight(tags: set[str]) -> float:
    w = 1.0
    framing = [FRAMING_WEIGHTS[t] for t in tags if t in FRAMING_WEIGHTS]
    if framing:
        w *= max(framing)
    angles = [ANGLE_WEIGHTS[t] for t in tags if t in ANGLE_WEIGHTS]
    if angles:
        w *= max(angles)
    if "solo" in tags:
        w *= SOLO_WEIGHT
    return w


def parse_boosts(specs: list[str] | None) -> dict[str, float]:
    """--boost hoyoverse=1.5 --boost blue_archive=1.2  ->  {copyright tag: factor}"""
    boosts: dict[str, float] = {}
    for spec in specs or []:
        for part in spec.split(","):
            name, _, factor = part.strip().partition("=")
            if not name:
                continue
            for tag in FRANCHISE_GROUPS.get(name, {name}):
                boosts[tag] = max(boosts.get(tag, 1.0), float(factor or 1.5))
    return boosts


def franchises(r: dict) -> list[str]:
    return [c for c in (r.get("copyrights") or "").split() if c not in NOT_A_FRANCHISE]


def popularity_weight(r: dict, pop: dict, strength: float, boosts: dict[str, float]) -> float:
    """Soft, log-scaled boost from recent franchise and character post counts."""
    cps = franchises(r)
    fr = max((pop["copyright"].get(c, 0) for c in cps), default=0)
    ch = max((pop["character"].get(c, 0) for c in r["characters"].split()), default=0)
    # e.g. Blue Archive (159k posts) + a top character (8k) -> ~3x; an obscure series -> ~1.1x
    score = 0.5 * math.log10(1 + fr / 1000) + 0.5 * math.log10(1 + ch / 100)
    return (1 + strength * score) * max((boosts.get(c, 1.0) for c in cps), default=1.0)


def cmd_sample(args):
    need("pyarrow")
    import pyarrow.parquet as pq
    from bisect import bisect_left

    src = DATA / "candidates.parquet"
    if not src.exists():
        sys.exit("Run `filter` first.")
    rows = pq.read_table(src).to_pylist()
    if "copyrights" not in rows[0]:
        sys.exit("candidates.parquet is from an older version; run `filter` again.")
    rng = random.Random(args.seed)
    boosts = parse_boosts(args.boost)

    pop_path = DATA / "popularity.json"
    pop = json.loads(pop_path.read_text(encoding="utf-8")) if pop_path.exists() else {"copyright": {}, "character": {}}
    strength = args.popularity if pop["copyright"] else 0.0
    if not pop["copyright"]:
        print("No popularity.json (run `filter` again); sampling without popularity.")

    # Favorites ranked within each upload year, so old posts don't win just by being old.
    favs_by_year = defaultdict(list)
    for r in rows:
        favs_by_year[r["year"]].append(r["favs"])
    for v in favs_by_year.values():
        v.sort()

    # Two weighted random orders without replacement (Efraimidis-Spirakis: key = u^(1/w)):
    # one with popularity, one without. Picks alternate between them by UNBOOSTED_SHARE.
    boosted, unboosted = [], []
    for r in rows:
        tags = set(r["tags"].split())
        year_favs = favs_by_year[r["year"]]
        quality = 0.75 + 0.5 * bisect_left(year_favs, r["favs"]) / max(1, len(year_favs) - 1)
        base = post_weight(tags) * quality
        boosted.append((rng.random() ** (1 / (base * popularity_weight(r, pop, strength, boosts))), r, tags))
        unboosted.append((rng.random() ** (1 / base), r, tags))
    boosted.sort(key=lambda x: x[0], reverse=True)
    unboosted.sort(key=lambda x: x[0], reverse=True)

    per_artist, per_char, per_franchise = Counter(), Counter(), Counter()
    franchise_cap = max(1, math.ceil(args.max_franchise_share * args.n))
    chosen, chosen_ids = [], set()

    def add(r, tags, force=False) -> bool:
        if r["id"] in chosen_ids:
            return False
        artists, chars, cps = r["artist"].split(), r["characters"].split(), franchises(r)
        if not force and (any(per_artist[a] >= args.max_per_artist for a in artists)
                          or any(per_char[c] >= args.max_per_character for c in chars)
                          or any(per_franchise[c] >= franchise_cap for c in cps)):
            return False
        per_artist.update(artists)
        per_char.update(chars)
        per_franchise.update(cps)
        chosen.append((r, tags))
        chosen_ids.add(r["id"])
        return True

    # Keep images that are already downloaded, so the set grows instead of starting over.
    image_dir = DATA / "images"
    existing = {int(p.stem) for p in image_dir.iterdir() if p.stem.isdigit()} if image_dir.exists() else set()
    kept_existing = 0
    if existing and not args.fresh:
        for r in rows:
            if r["id"] in existing and add(r, set(r["tags"].split()), force=True):
                kept_existing += 1

    positions = {"boosted": 0, "unboosted": 0}
    orders = {"boosted": boosted, "unboosted": unboosted}
    picks = Counter()
    while len(chosen) < args.n:
        name = "unboosted" if rng.random() < args.unboosted_share else "boosted"
        if positions[name] >= len(orders[name]):
            name = "boosted" if name == "unboosted" else "unboosted"
            if positions[name] >= len(orders[name]):
                break
        order = orders[name]
        while positions[name] < len(order):
            _, r, tags = order[positions[name]]
            positions[name] += 1
            if add(r, tags):
                picks[name] += 1
                break

    out_path = DATA / "selection.csv"
    # Downloaded images that aren't candidates under the current rules (e.g. added with
    # `tag --without portrait`) keep their existing metadata rows.
    carried = []
    if out_path.exists() and not args.fresh:
        with open(out_path, encoding="utf-8") as fh:
            carried = [r for r in csv.DictReader(fh)
                       if r["id"].isdigit() and int(r["id"]) in existing and int(r["id"]) not in chosen_ids]
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=SELECTION_FIELDS, extrasaction="ignore", restval="")
        w.writeheader()
        w.writerows(selection_row(r) for r, _ in chosen)
        w.writerows(carried)

    print(f"Selected {len(chosen):,} of {len(rows):,} candidates -> {out_path}")
    print(f"  {kept_existing:,} already downloaded, {picks['boosted']:,} popularity-weighted, "
          f"{picks['unboosted']:,} unweighted picks  (popularity strength {strength}, "
          f"franchise cap {franchise_cap:,}{', boosts ' + str(sorted(set(args.boost or []))) if boosts else ''})")
    if len(chosen) < args.n:
        print("  (fewer than requested: loosen caps or the filter)")

    def mix(items):
        counts = Counter(c for r in items for c in (r.get("copyrights") or "").split())
        return counts
    chosen_mix = mix(r for r, _ in chosen)
    pool_mix = mix(rows)
    print("\n  Franchise mix (sample share vs. share of all candidates):")
    no_franchise = sum(1 for r, _ in chosen if not franchises(r))
    for c, n in chosen_mix.most_common(16):
        print(f"    {c:32s} {n:>6,}  {n / len(chosen):6.1%}   pool {pool_mix[c] / len(rows):6.1%}")
    print(f"    {'(no franchise / original only)':32s} {no_franchise:>6,}  {no_franchise / max(1, len(chosen)):6.1%}")
    for group, tags in FRANCHISE_GROUPS.items():
        n = sum(1 for r, _ in chosen if set(franchises(r)) & tags)
        p = sum(1 for r in rows if set(franchises(r)) & tags)
        print(f"    group {group:26s} {n:>6,}  {n / max(1, len(chosen)):6.1%}   pool {p / len(rows):6.1%}")

    tag_counts = Counter(t for _, tags in chosen for t in tags)
    print(f"  distinct artists: {len(per_artist):,}   distinct characters: {len(per_char):,}")
    print("  angle tags:   " + ", ".join(f"{t} {tag_counts[t]}" for t in ANGLE_WEIGHTS))
    print("  framing tags: " + ", ".join(f"{t} {tag_counts[t]}" for t in FRAMING_WEIGHTS))
    years = Counter(r["year"] for r, _ in chosen)
    print("  years:        " + ", ".join(f"{y}:{years[y]}" for y in sorted(years)))


# ---------------------------------------------------------------------------
# 3. download
# ---------------------------------------------------------------------------

def cmd_download(args):
    need("cheesechaser")
    from cheesechaser.datapool import Danbooru2024SfwDataPool

    src = DATA / "selection.csv"
    if not src.exists():
        sys.exit("Run `sample` first.")
    with open(src, encoding="utf-8") as fh:
        ids = [int(r["id"]) for r in csv.DictReader(fh)]
    download_ids(ids, args)


def download_ids(ids: list[int], args) -> None:
    need("cheesechaser")
    from cheesechaser.datapool import Danbooru2024SfwDataPool

    dst = DATA / "images"
    dst.mkdir(parents=True, exist_ok=True)
    have = {int(p.stem) for p in dst.iterdir() if p.stem.isdigit()}
    todo = [i for i in ids if i not in have]
    print(f"{len(ids):,} selected, {len(have & set(ids)):,} already downloaded, fetching {len(todo):,} ...")
    if args.max_side:
        shrink_images(dst, args.max_side)  # also shrinks previously downloaded originals
    if todo:
        pool = Danbooru2024SfwDataPool()
        # In chunks, shrinking after each, so full-size originals never pile up on disk.
        for start in range(0, len(todo), args.chunk):
            chunk = todo[start:start + args.chunk]
            pool.batch_download_to_directory(resource_ids=chunk, dst_dir=str(dst), max_workers=args.workers,
                                             save_metainfo=False, silent=True)
            if args.max_side:
                shrink_images(dst, args.max_side)
            print(f"  downloaded {min(start + args.chunk, len(todo)):,} / {len(todo):,}", flush=True)
    files = [p for p in dst.iterdir() if p.stem.isdigit()]
    size = sum(p.stat().st_size for p in files)
    print(f"\n{len(files):,} images in {dst} ({size / 1e9:.2f} GB)")


# ---------------------------------------------------------------------------
# tag: add every candidate with a given tag
# ---------------------------------------------------------------------------

SELECTION_FIELDS = ["id", "score", "favs", "width", "height", "year", "artist", "characters", "copyrights", "url"]


def selection_row(r: dict) -> dict:
    return {"id": r["id"], "score": r["score"], "favs": r["favs"], "width": r["width"], "height": r["height"],
            "year": r["year"], "artist": r["artist"], "characters": r["characters"],
            "copyrights": r["copyrights"], "url": f"https://danbooru.donmai.us/posts/{r['id']}"}


def apply_without(specs: list[str] | None) -> set[str]:
    """Drop tags from the rules for this run only (required or excluded tags)."""
    global REQUIRE_ALL, REQUIRE_ANY, EXCLUDE
    drop = {t.strip() for spec in specs or [] for t in spec.split(",") if t.strip()}
    unknown = drop - REQUIRE_ALL - REQUIRE_ANY - EXCLUDE
    if unknown:
        print(f"Note: not rule tags, ignored: {', '.join(sorted(unknown))}")
    REQUIRE_ALL, REQUIRE_ANY, EXCLUDE = REQUIRE_ALL - drop, REQUIRE_ANY - drop, EXCLUDE - drop
    return drop - unknown


def describe_rules() -> str:
    parts = [f"rating {'/'.join(sorted(ALLOWED_RATINGS))}", f"short side >= {MIN_SHORT_SIDE}px",
             f"score >= {MIN_SCORE}"]
    if REQUIRE_ALL:
        parts.append("must have " + " + ".join(sorted(REQUIRE_ALL)))
    if REQUIRE_ANY:
        parts.append("one of " + " / ".join(sorted(REQUIRE_ANY)))
    parts.append(f"{len(EXCLUDE)} excluded tags")
    return ", ".join(parts)


def candidate_from_meta(row: dict) -> dict:
    return {"id": row["id"], "score": row["score"], "favs": row["fav_count"] or 0,
            "width": row["image_width"], "height": row["image_height"],
            "year": int((row["created_at"] or "0")[:4] or 0), "artist": row["tag_string_artist"] or "",
            "characters": row["tag_string_character"] or "", "copyrights": row["tag_string_copyright"] or "",
            "tags": row["tag_string"]}


def scan_metadata_for_tags(wanted: set[str], local: str | None) -> tuple[list[dict], int, Counter]:
    """Stream the full metadata with the current (possibly relaxed) rules.
    Returns (posts with the tags that pass the rules, posts with the tags, rejection reasons)."""
    need("pyarrow")
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    if local:
        source = open(local, "rb")
    else:
        from huggingface_hub import HfFileSystem
        source = HfFileSystem().open(REPO_PATH, "rb", block_size=16 * 1024 * 1024)

    matches, with_tags, reasons = [], 0, Counter()
    with source:
        pf = pq.ParquetFile(source)
        n = pf.metadata.num_row_groups
        for g in range(n):
            print(f"  scanning metadata {g + 1}/{n} ...", flush=True)
            table = pf.read_row_group(g, columns=META_COLUMNS)
            mask = None
            for tag in wanted:  # cheap substring pre-filter, confirmed exactly below
                m = pc.match_substring(table["tag_string"], tag)
                mask = m if mask is None else pc.and_(mask, m)
            for row in table.filter(mask).to_pylist():
                if not wanted <= set((row["tag_string"] or "").split()):
                    continue
                with_tags += 1
                reason = check_row(row)
                if reason:
                    reasons[reason] += 1
                else:
                    matches.append(candidate_from_meta(row))
    return matches, with_tags, reasons


def cmd_tag(args):
    need("pyarrow")
    import pyarrow.parquet as pq

    wanted = set(args.tags)
    dropped = apply_without(args.without)
    print(f"Rules: {describe_rules()}")

    with_tags, reasons = None, Counter()
    if dropped:
        # candidates.parquet only holds posts that passed the normal rules, so rescan everything.
        print(f"Relaxed for this run: {', '.join(sorted(dropped))}. Scanning the full metadata (~2 min) ...")
        matches, with_tags, reasons = scan_metadata_for_tags(wanted, args.local)
    else:
        src = DATA / "candidates.parquet"
        if not src.exists():
            sys.exit("Run `filter` first (it applies the rules: rating, size, portrait, 1girl/1boy, exclusions).")
        rows = pq.read_table(src).to_pylist()
        matches = [r for r in rows if wanted <= set(r["tags"].split())]
    matches.sort(key=lambda r: r["favs"], reverse=True)  # most-favorited first if --limit is used

    image_dir = DATA / "images"
    have = {int(p.stem) for p in image_dir.iterdir() if p.stem.isdigit()} if image_dir.exists() else set()
    not_downloaded = [r for r in matches if r["id"] not in have]
    new = not_downloaded[:args.limit] if args.limit else not_downloaded

    # Size / time estimates from what's already on disk (10k run: ~0.2 s download, ~0.4 s measuring).
    files = [p for p in image_dir.iterdir() if p.stem.isdigit()] if image_dir.exists() else []
    avg_mb = (sum(p.stat().st_size for p in files[:2000]) / min(len(files), 2000) / 1e6) if files else 0.45
    minutes = len(new) * (0.21 + (0.42 if args.process else 0)) / 60

    print(f"\nTag: {' + '.join(sorted(wanted))}")
    if with_tags is not None:
        print(f"  posts with the tag:   {with_tags:>7,}")
        if reasons:
            print("    rejected: " + ", ".join(f"{k} {v:,}" for k, v in reasons.most_common()))
    print(f"  pass the rules:       {len(matches):>7,}")
    print(f"  already downloaded:   {len(matches) - len(not_downloaded):>7,}")
    limit_note = f"  (--limit {args.limit}, most-favorited first)" if args.limit and len(not_downloaded) > args.limit else ""
    print(f"  to download:          {len(new):>7,}{limit_note}")
    if new:
        print(f"  estimated:            ~{len(new) * avg_mb:,.0f} MB, ~{max(1, round(minutes)):,} min"
              f"{' including angle measurement' if args.process else ''}")

    if not matches:
        print("\nNo matches. Check the exact Danbooru tag name (e.g. furina_(genshin_impact)), or relax a rule "
              "with --without portrait.")
        return
    if args.dry_run or not new:
        return
    if not args.yes:
        try:
            answer = input(f"\nDownload {len(new):,} images? [y/N] ").strip().lower()
        except EOFError:
            print("\nNo terminal to ask in; re-run with --yes to proceed.")
            return
        if answer not in {"y", "yes"}:
            print("Cancelled.")
            return

    # Add to selection.csv so `select` has artist / character / series info for the new images.
    sel_path = DATA / "selection.csv"
    existing = []
    if sel_path.exists():
        with open(sel_path, encoding="utf-8") as fh:
            existing = list(csv.DictReader(fh))
    known = {str(r["id"]) for r in existing}
    with open(sel_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=SELECTION_FIELDS, extrasaction="ignore", restval="")
        w.writeheader()
        w.writerows(existing)
        w.writerows(selection_row(r) for r in matches if str(r["id"]) not in known)

    download_ids([r["id"] for r in new], args)

    if args.process:
        import subprocess
        from manneko import ROOT
        print("\nMeasuring angles for the new images ...", flush=True)
        subprocess.run([sys.executable, "-m", "manneko.pose.estimate_pose", str(DATA / "images"),
                        "-o", str(DATA / "pose"), "--no-overlays"], check=True, cwd=ROOT)
        cmd_select(argparse.Namespace(pose=str(DATA / "pose"), min_face_score=0.7, min_points=9,
                                      max_error=0.15, keep_ambiguous=False))
    else:
        print("\nNext (only the new images get measured):\n"
              "  python -m manneko.pose.estimate_pose data/images -o data/pose --no-overlays\n"
              "  python -m manneko.pipeline.danbooru_pipeline select")


def shrink_images(folder: Path, max_side: int) -> None:
    """Re-save images larger than max_side (and all PNG/WebP) as JPEG, to save disk space."""
    import cv2
    import numpy as np
    from concurrent.futures import ThreadPoolExecutor

    def shrink(p: Path) -> int:
        ext = p.suffix.lower()
        if ext not in {".jpg", ".jpeg", ".png", ".webp"}:
            return 0
        if ext in {".jpg", ".jpeg"} and p.stat().st_size < 300_000:
            return 0  # small JPEGs can't be much over max_side
        img = cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if img is None:
            return 0
        h, w = img.shape[:2]
        scale = max_side / max(h, w)
        if scale >= 1 and ext in {".jpg", ".jpeg"}:
            return 0
        if img.dtype != np.uint8:
            img = (img / 257).astype(np.uint8)
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.shape[2] == 4:  # transparent PNG: flatten onto white
            alpha = img[:, :, 3:4].astype(np.float32) / 255
            img = (img[:, :, :3] * alpha + 255 * (1 - alpha)).astype(np.uint8)
        if scale < 1:
            img = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        old_size = p.stat().st_size
        if not ok or (scale >= 1 and len(buf) >= old_size):
            return 0  # e.g. flat line-art PNGs that are smaller as PNG
        tmp = p.with_name(p.stem + ".tmp.jpg")
        buf.tofile(str(tmp))
        tmp.replace(p.with_suffix(".jpg"))
        if ext != ".jpg":
            p.unlink()
        return old_size - len(buf)

    files = [p for p in folder.iterdir() if p.stem.isdigit()]
    with ThreadPoolExecutor(max_workers=8) as ex:
        saved = sum(ex.map(shrink, files))
    if saved > 1e6:
        print(f"  shrank images, saved {saved / 1e9:.2f} GB", flush=True)


# ---------------------------------------------------------------------------
# 5. select
# ---------------------------------------------------------------------------

def cmd_select(args):
    results = Path(args.pose) / "results.csv"
    if not results.exists():
        sys.exit(f"{results} not found. Run: python -m manneko.pose.estimate_pose data/images -o {args.pose} --no-overlays")

    meta = {}
    sel = DATA / "selection.csv"
    if sel.exists():
        with open(sel, encoding="utf-8") as fh:
            meta = {r["id"]: r for r in csv.DictReader(fh)}

    kept, reasons = [], Counter()
    images_with_face = set()
    image_dir = DATA / "images"
    present = {p.name for p in image_dir.iterdir()} if image_dir.exists() else set()
    with open(results, encoding="utf-8") as fh:
        # One row per (image, face): the latest wins if an image was measured more than once.
        latest = {(r["image"].replace("\\", "/"), r["face"]): r for r in csv.DictReader(fh)}
        for r in latest.values():
            image_id = Path(r["image"]).stem
            if present and Path(r["image"]).name not in present:
                reasons["image deleted"] += 1
                continue
            images_with_face.add(image_id)
            if r["yaw"] == "":
                reasons["no pose"] += 1
            elif float(r["det_score"]) < args.min_face_score:
                reasons["low face score"] += 1
            elif int(r["n_points"]) < args.min_points:
                reasons["few landmarks"] += 1
            elif float(r["rel_error"]) > args.max_error:
                reasons["bad fit"] += 1
            elif r["ambiguous"] == "True" and not args.keep_ambiguous:
                reasons["ambiguous"] += 1
            else:
                m = meta.get(image_id, {})
                kept.append({"id": image_id, "file": r["image"], "face": r["face"], "bbox": r.get("bbox", ""),
                             "yaw": r["yaw"], "pitch": r["pitch"],
                             "roll": r["roll"], "fit_error": r["rel_error"], "det_score": r["det_score"],
                             "artist": m.get("artist", ""), "characters": m.get("characters", ""),
                             "copyrights": m.get("copyrights", ""),
                             "url": m.get("url", f"https://danbooru.donmai.us/posts/{image_id}")})

    n_images = sum(1 for p in (DATA / "images").glob("*") if p.stem.isdigit()) if (DATA / "images").exists() else 0
    out_path = DATA / "final.csv"
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        if kept:
            w = csv.DictWriter(fh, fieldnames=list(kept[0]))
            w.writeheader()
            w.writerows(kept)

    total_faces = len(kept) + sum(reasons.values())
    print(f"Images: {n_images:,}   with a detected face: {len(images_with_face):,}")
    print(f"Faces: {total_faces:,}   kept: {len(kept):,} ({len(kept) / max(1, total_faces):.0%}) -> {out_path}")
    for reason, n in reasons.most_common():
        print(f"  dropped, {reason:15s} {n:>7,}")

    # Coverage: how many references per angle bucket the site would have.
    def histogram(name, key, lo, hi, step):
        bins = Counter(min(hi - step, max(lo, math.floor(float(k[key]) / step) * step)) for k in kept)
        peak = max(bins.values(), default=1)
        print(f"\n{name} coverage:")
        for b in range(lo, hi, step):
            n = bins.get(b, 0)
            print(f"  {b:+4d}..{b + step:+4d}  {n:>6,}  {'#' * round(40 * n / peak)}")

    histogram("Yaw", "yaw", -90, 90, 15)
    histogram("Pitch", "pitch", -60, 60, 15)


# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# post-tags: the few general tags the reference browser filters on
# ---------------------------------------------------------------------------

# Counted people (1girl, 2boys, 6+girls, multiple_boys...), plus solo, colour and style tags.
# The browser reads data/post_tags.csv through app.py; anything not listed here is dropped.
POST_TAG_PEOPLE = re.compile(r"^(\d\+?(girl|boy)s?|multiple_(girls|boys)|1other|multiple_others)$")
POST_TAG_KEEP = {"solo", "monochrome", "greyscale", "chibi", "sketch", "lineart"}


def keep_post_tag(tag: str) -> bool:
    return tag in POST_TAG_KEEP or bool(POST_TAG_PEOPLE.match(tag))


def cmd_post_tags(args):
    """For every downloaded image, save its people/colour/style tags to data/post_tags.csv
    (one full metadata scan, reading only the id and tag columns)."""
    pa = need("pyarrow")
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    image_dir = DATA / "images"
    ids = {int(p.stem) for p in image_dir.iterdir() if p.stem.isdigit()} if image_dir.exists() else set()
    if not ids:
        sys.exit("No downloaded images in data/images.")
    print(f"Looking up tags for {len(ids):,} downloaded posts ...")

    if args.local:
        source = open(args.local, "rb")
    else:
        from huggingface_hub import HfFileSystem
        source = HfFileSystem().open(REPO_PATH, "rb", block_size=16 * 1024 * 1024)

    found: dict[int, str] = {}
    start = time.time()
    with source:
        pf = pq.ParquetFile(source)
        n = pf.metadata.num_row_groups
        for g in range(n):
            table = pf.read_row_group(g, columns=["id", "tag_string"])
            wanted = pa.array(sorted(ids), type=table.schema.field("id").type)
            for row in table.filter(pc.is_in(table["id"], value_set=wanted)).to_pylist():
                found[int(row["id"])] = " ".join(t for t in (row["tag_string"] or "").split() if keep_post_tag(t))
            print(f"  row group {g + 1}/{n}: {len(found):,} found ({time.time() - start:.0f} s)", flush=True)

    out = DATA / "post_tags.csv"
    tmp = out.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "tags"])
        for i in sorted(found):
            w.writerow([i, found[i]])
    tmp.replace(out)
    counts = Counter(t for tags in found.values() for t in tags.split())
    print(f"\nWrote {out} for {len(found):,} of {len(ids):,} posts.")
    for tag, c in counts.most_common(15):
        print(f"  {tag:18} {c:>7,}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("filter", help="stream metadata and apply hard filters")
    p.add_argument("--row-groups", type=int, default=0,
                   help="only read the first N of the 7 metadata row groups (~920k posts each); 0 = all")
    p.add_argument("--local", help="use a local metadata.parquet instead of streaming")
    p.add_argument("--require-all", help="comma-separated tags a post must all have (default: portrait)")
    p.add_argument("--require-any", help="comma-separated tags, at least one required (default: 1girl,1boy)")
    p.add_argument("--without", action="append", help="drop rule tags (required or excluded), e.g. portrait,chibi")
    p.set_defaults(func=cmd_filter)

    p = sub.add_parser("sample", help="pick a diverse weighted sample")
    p.add_argument("-n", type=int, default=15000, help="images to select (oversample: many get dropped later)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-per-artist", type=int, default=MAX_PER_ARTIST)
    p.add_argument("--max-per-character", type=int, default=MAX_PER_CHARACTER)
    p.add_argument("--popularity", type=float, default=POPULARITY_STRENGTH,
                   help="how much popular franchises/characters are favored (0 = off)")
    p.add_argument("--max-franchise-share", type=float, default=MAX_FRANCHISE_SHARE,
                   help="max share of the sample from one franchise (0.1 = 10%%)")
    p.add_argument("--unboosted-share", type=float, default=UNBOOSTED_SHARE,
                   help="share of picks that ignore popularity, for style variety")
    p.add_argument("--boost", action="append",
                   help="extra boost for a franchise tag or group, e.g. hoyoverse=1.5 (repeatable)")
    p.add_argument("--fresh", action="store_true", help="don't keep already-downloaded images in the selection")
    p.set_defaults(func=cmd_sample)

    p = sub.add_parser("download", help="download selected images")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max-side", type=int, default=2048,
                   help="shrink images so the long side is at most this many pixels (0 = keep originals)")
    p.add_argument("--chunk", type=int, default=1000, help="download in chunks of this many images")
    p.set_defaults(func=cmd_download)

    p = sub.add_parser("tag", help="download every post with a tag (same rules as filter)")
    p.add_argument("tags", nargs="+", help="Danbooru tag(s); a post must have all of them, e.g. furina_(genshin_impact)")
    p.add_argument("--limit", type=int, default=0, help="only add the N most-favorited new posts")
    p.add_argument("--without", action="append",
                   help="drop rule tags for this run, e.g. --without portrait or --without portrait,chibi "
                        "(required or excluded tags; triggers a full metadata scan)")
    p.add_argument("--yes", "-y", action="store_true", help="don't ask before downloading")
    p.add_argument("--dry-run", action="store_true", help="just show the counts")
    p.add_argument("--local", help="local metadata.parquet for --without scans instead of streaming")
    p.add_argument("--process", action="store_true", help="also measure angles for new images and run select")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--max-side", type=int, default=2048)
    p.add_argument("--chunk", type=int, default=1000)
    p.set_defaults(func=cmd_tag)

    p = sub.add_parser("select", help="keep confident faces from pose results")
    p.add_argument("--pose", default=str(DATA / "pose"), help="estimate_pose.py output folder")
    p.add_argument("--min-face-score", type=float, default=0.7)
    p.add_argument("--min-points", type=int, default=9)
    p.add_argument("--max-error", type=float, default=0.15)
    p.add_argument("--keep-ambiguous", action="store_true")
    p.set_defaults(func=cmd_select)

    p = sub.add_parser("post-tags", help="save people/colour/style tags of downloaded posts for the browser filters")
    p.add_argument("--local", help="local metadata.parquet instead of streaming")
    p.set_defaults(func=cmd_post_tags)

    args = ap.parse_args()
    sys.stdout.reconfigure(errors="replace")
    args.func(args)


if __name__ == "__main__":
    main()
