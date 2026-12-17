"""Bring the answers given on hyoseong.dev/manneko/train into the label files.

The Worker keeps each batch the phone sent as train/inbox/<batch>.json in R2. This reads the ones
not imported yet (dist/manneko-train/imported.txt) and writes, per face, the latest answer:

  * Keep / skip  -> <labels>/quality.jsonl, Keep as good and Skip as poor (via "phone"; a skip keeps
                    the reasons picked for it, see SKIP_REASONS), the same
                    records the local Keep / skip page writes. Retrain the quality model afterwards
                    (the keep-skip-all page does it by itself after 25 ratings, or run
                    `hq quality ... --also ...` by hand).
  * Angles       -> <labels>/labels.jsonl as a "clear" review (the pose checker's Review mode), or
                    "random" (its Random mode: hq round's test set) for random-queue faces,
                    with the image copied into <labels>/images/ like the checker does.
    Angle skips  -> <labels>/skipped.jsonl.

A face whose box moved since the queue was made is left out (the answer was about another box).

    .venv-gpu/Scripts/python.exe deploy/manneko/train_import.py [--dry-run]
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import re
import sys
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train_pack  # noqa: E402  (also puts the repo root on sys.path)
import upload_r2  # noqa: E402

OUT = train_pack.OUT
IMPORTED = OUT / "imported.txt"
AXES = ("yaw", "pitch", "roll")


# Why a face was skipped (the phone's optional reason buttons), as saved in quality.jsonl.
SKIP_REASONS = {"low_res": "low res", "anatomy": "unwanted anatomy", "unclear_face": "unclear or covered face"}


def r2(env: dict, method: str, key: str = "", query: dict | None = None) -> bytes:
    """A signed S3 request to the bucket (signature v4, as upload_r2.put)."""
    host = f"{env['R2_ACCOUNT_ID']}.r2.cloudflarestorage.com"
    path = f"/{upload_r2.BUCKET}/{quote(key, safe='/')}" if key else f"/{upload_r2.BUCKET}"
    qs = "&".join(f"{quote(k, safe='')}={quote(str(v), safe='')}" for k, v in sorted((query or {}).items()))
    now = datetime.now(timezone.utc)
    amz, day = now.strftime("%Y%m%dT%H%M%SZ"), now.strftime("%Y%m%d")
    payload = hashlib.sha256(b"").hexdigest()
    signed = {"host": host, "x-amz-content-sha256": payload, "x-amz-date": amz}
    names = ";".join(sorted(signed))
    canonical = "\n".join([method, path, qs, "".join(f"{k}:{signed[k]}\n" for k in sorted(signed)), names, payload])
    scope = f"{day}/auto/s3/aws4_request"
    to_sign = "\n".join(["AWS4-HMAC-SHA256", amz, scope, hashlib.sha256(canonical.encode()).hexdigest()])
    k = upload_r2._hmac(upload_r2._hmac(upload_r2._hmac(upload_r2._hmac(
        ("AWS4" + env["R2_SECRET_ACCESS_KEY"]).encode(), day), "auto"), "s3"), "aws4_request")
    signature = hmac.new(k, to_sign.encode(), hashlib.sha256).hexdigest()
    headers = {"x-amz-content-sha256": payload, "x-amz-date": amz,
               "Authorization": f"AWS4-HMAC-SHA256 Credential={env['R2_ACCESS_KEY_ID']}/{scope}, "
                                f"SignedHeaders={names}, Signature={signature}"}
    url = f"https://{host}{path}" + (f"?{qs}" if qs else "")
    with urllib.request.urlopen(urllib.request.Request(url, method=method, headers=headers), timeout=60) as res:
        return res.read()


def inbox(env: dict) -> list[str]:
    keys, token = [], None
    while True:
        q = {"list-type": "2", "prefix": "train/inbox/"}
        if token:
            q["continuation-token"] = token
        root = ET.fromstring(r2(env, "GET", query=q))
        ns = {"s": root.tag.split("}")[0].strip("{")} if root.tag.startswith("{") else {"s": ""}
        pre = "s:" if ns["s"] else ""
        keys += [e.text for e in root.iterfind(f".//{pre}Contents/{pre}Key", ns)]
        if (root.findtext(f"{pre}IsTruncated", default="false", namespaces=ns)) != "true":
            return keys
        token = root.findtext(f"{pre}NextContinuationToken", namespaces=ns)


def pack_items() -> dict:
    """Face key -> its queue entry, over every queue made (later queues win)."""
    items = {}
    for path in sorted((OUT / "packs").glob("*.json")) + [OUT / "pack.json"]:
        if path.exists():
            pack = json.loads(path.read_text(encoding="utf8"))
            for item in pack["items"] + pack["angles"]:
                items[item["key"]] = item
    return items


def append(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true", help="show what would be written; write nothing")
    args = ap.parse_args()
    sys.stdout.reconfigure(errors="replace")
    from manneko import app

    env = upload_r2.load_env()
    done = set(IMPORTED.read_text(encoding="utf8").split()) if IMPORTED.exists() else set()
    new = [k for k in inbox(env) if k not in done]
    if not new:
        print("Nothing new from the phone.")
        return
    answers = []
    for key in new:
        answers += json.loads(r2(env, "GET", key))["answers"]
    answers.sort(key=lambda a: a.get("at") or 0)
    latest = {}
    for a in answers:
        latest[(a["t"], a["key"])] = a   # later answers replace earlier ones
    print(f"{len(new)} batch(es) from the phone: {len(answers)} answers, {len(latest)} faces")

    items = pack_items()
    libs = {lib.name: lib for lib in train_pack.libraries()}
    for lib in libs.values():
        lib.refs.refs()   # loads the faces (_by_key is filled lazily)
    out: dict[Path, list[dict]] = {}
    counts = {"good": 0, "poor": 0, "angle": 0, "skip": 0, "left out": 0, **{f"skip: {v}": 0 for v in SKIP_REASONS.values()}}
    for (t, key), a in latest.items():
        if a.get("undo"):
            continue
        name, _, local = key.partition(":")
        lib, item = libs.get(name), items.get(key)
        ref = lib.refs._by_key.get(local) if lib else None
        if lib and not ref and item and item.get("mode") == "random":   # random faces may lie outside the library
            ref = {"id": item["id"], "file": item["file"], "bbox": item["bbox"], **item["pose"]}
        if not ref or not item or not app.same_face(item.get("bbox"), ref.get("bbox")):
            counts["left out"] += 1
            continue
        ns = int(a["at"]) * 1_000_000
        if t == "q" and a.get("rating") in ("good", "poor"):
            out.setdefault(lib.labels / "quality.jsonl", []).append(dict(
                key=local, rating=a["rating"], saved_ns=ns, file=ref["file"], bbox=ref["bbox"],
                metrics=ref.get("metrics"), detail=ref.get("detail"), via="phone", predicted=item.get("qp"),
                **({"reasons": reasons} if (reasons := [r for r in a.get("reasons") or () if r in SKIP_REASONS])
                   and a["rating"] == "poor" else {})))
            counts[a["rating"]] += 1
            for r in reasons if a["rating"] == "poor" else ():
                counts[f"skip: {SKIP_REASONS[r]}"] += 1
            continue
        if t != "a":
            continue
        mode = item.get("mode") or "clear"   # random: hq round's test set, never trained on
        source = {"key": local, "id": ref["id"], "face": int(local.split("_")[1]), "mode": mode,
                  "via": "phone", "reasons": (["Low pose confidence"] if mode == "clear" else [])
                  + list(item.get("reasons") or []),
                  "baseline": {k: ref[k] for k in AXES}, "confidence": ref.get("confidence"),
                  "detail": ref.get("detail")}
        if a.get("skip"):
            out.setdefault(lib.labels / "skipped.jsonl", []).append({"source": source, "note": "phone"})
            counts["skip"] += 1
            continue
        label = a.get("label")
        if not app.valid_angles(label):
            counts["left out"] += 1
            continue
        path = lib.refs._image_path(ref["id"], ref["file"])
        data = path.read_bytes() if path else None
        if not data:
            counts["left out"] += 1
            continue
        sha1 = hashlib.sha1(data).hexdigest()
        ext = path.suffix.lower() if path.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp") else ".png"
        image = lib.labels / "images" / f"{sha1}{ext}"
        if not args.dry_run and not image.exists():
            image.parent.mkdir(parents=True, exist_ok=True)
            image.write_bytes(data)
        out.setdefault(lib.labels / "labels.jsonl", []).append({
            "sha1": sha1, "filename": path.name, "image": f"images/{sha1}{ext}", "face": source["face"],
            "bbox": ref["bbox"], "predicted": item.get("pose"), "template_id": None,
            "estimator": f"{item.get('estimator') or 'v2'} library (phone review)", "label": {k: float(label[k]) for k in AXES},
            "human_confidence": a.get("confidence") if a.get("confidence") in range(1, 11) else None, "note": "phone", "saved_ns": ns, "source": source})
        counts["angle"] += 1

    print(f"Keep {counts['good']}, skip {counts['poor']}; angles {counts['angle']}, angle skips {counts['skip']}; "
          f"left out {counts['left out']} (face gone or its box moved)")
    if counts["poor"]:
        print("Skip reasons: " + ", ".join(f"{v} {counts[f'skip: {v}']}" for v in SKIP_REASONS.values())
              + f" (of {counts['poor']} skips)")
    for path, rows in out.items():
        print(f"  {len(rows):4d} -> {path}")
    if args.dry_run:
        print("Dry run: nothing written.")
        return
    for path, rows in out.items():
        append(path, rows)
    with IMPORTED.open("a", encoding="utf8") as fh:
        fh.write("".join(k + "\n" for k in new))
    print("Done. Retrain the quality model to use the new ratings (the keep-skip-all page does it "
          "after 25 ratings of its own; or run hq quality by hand).")


if __name__ == "__main__":
    main()
