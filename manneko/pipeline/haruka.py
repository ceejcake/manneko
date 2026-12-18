"""Haruka tagger (KaraKaraWitch/haruka-tagger, the model behind foidfinder) over a library.

EVA02-B/14 at 448 px with an 18-query attention head, 98,782 Danbooru tags (general,
character, copyright, artist, rating, year). Apache-2.0. The weights and tag list live in
models/haruka-tagger/ (haruka-tagger.safetensors + haruka-tagger_metadata.json from
https://huggingface.co/KaraKaraWitch/haruka-tagger). The model code follows the
repository's haruka_infer.py, batched.

    python -m manneko.pipeline.haruka --data data_hq          # tag images not tagged yet
    python -m manneko.pipeline.haruka --data data_hq --limit 300

Writes <data>/tags_haruka.csv, one row per image, appended as it goes:
    id, model, rating, <KEY_TAGS scores...>, tags
`tags` is JSON {tag: probability} for every tag at or above KEEP (artists ARTIST_KEEP);
KEY_TAGS are always stored, however low, because filters read them. Rerunning tags only
images not in the file, so new images are picked up; a new model version retags all.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from manneko import ROOT

MODEL_DIR = ROOT / "models" / "haruka-tagger"
WEIGHTS = "haruka-tagger.safetensors"
META = "haruka-tagger_metadata.json"
BACKBONE = "eva02_base_patch14_448.mim_in22k_ft_in22k_in1k"
SIZE = 448
KEEP = 0.2            # general / character / copyright tags stored at or above this
ARTIST_KEEP = 0.15
# Always stored: the layout filter's tags (layout.py) and other image-level signals.
KEY_TAGS = ("comic", "4koma", "2koma", "collage", "column_lineup", "split_screen",
            "multiple_views", "upside-down", "sideways", "realistic", "photorealistic",
            "cosplay", "3d", "blurry", "pixelated", "sketch", "monochrome", "greyscale",
            "portrait", "close-up")
RATINGS = ("general", "sensitive", "questionable", "explicit")
COLUMNS = ["id", "model", "rating", *KEY_TAGS, "tags"]
IMAGE_TYPES = {".jpg", ".jpeg", ".png", ".webp"}
OUT_NAME = "tags_haruka.csv"
PREFETCH = 4          # batches of images decoded ahead of the GPU


def model_version(model_dir: Path = MODEL_DIR) -> str:
    """Short id of the weights file (size + hash of its first MiB): rows tagged by other
    weights are retagged."""
    path = Path(model_dir) / WEIGHTS
    h = hashlib.sha1(str(path.stat().st_size).encode())
    with open(path, "rb") as fh:
        h.update(fh.read(1 << 20))
    return "haruka-" + h.hexdigest()[:10]


def load_image(path: Path):
    """uint8 CHW, 448 square: fit inside, centred on white (haruka_infer.decode_and_pad_bytes)."""
    from PIL import Image
    try:
        with Image.open(path) as img:
            if img.mode != "RGB":
                img = img.convert("RGBA")
                bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
                bg.alpha_composite(img)
                img = bg.convert("RGB")
            w, h = img.size
            scale = min(SIZE / w, SIZE / h)
            nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
            img = img.resize((nw, nh), Image.Resampling.BICUBIC)
            canvas = Image.new("RGB", (SIZE, SIZE), (255, 255, 255))
            canvas.paste(img, ((SIZE - nw) // 2, (SIZE - nh) // 2))
            return np.asarray(canvas, dtype=np.uint8).transpose(2, 0, 1).copy()
    except (OSError, ValueError):
        return None


class Haruka:
    """The tagger on the GPU (CPU fallback). Call with uint8 CHW arrays -> (B, T) probabilities."""

    def __init__(self, model_dir: Path | None = None, device: str | None = None):
        import timm
        import torch
        import torch.nn as nn
        from safetensors.torch import load_file

        model_dir = Path(model_dir or MODEL_DIR)
        for name in (WEIGHTS, META):
            if not (model_dir / name).exists():
                raise SystemExit(f"Haruka tagger file missing: {model_dir / name} "
                                 "(from https://huggingface.co/KaraKaraWitch/haruka-tagger)")
        meta = json.loads((model_dir / META).read_text(encoding="utf-8"))
        total = int(meta["total_tags"])
        self.names = [meta["idx_to_tag"][str(i)] for i in range(total)]
        self.cats = [meta["tag_to_category"].get(t, "general") for t in self.names]
        sd = load_file(str(model_dir / WEIGHTS))
        q = sd["head_pool.q_child"].shape[1] * sd["head_pool.q_child"].shape[2]
        if "head_pool.q_coarse_bias" not in sd or int(sd["head.bias"].shape[0]) != total:
            raise SystemExit("Unexpected Haruka checkpoint layout (needs the 18-query slot_sigmoid head).")

        backbone = timm.create_model(BACKBONE, pretrained=False, num_classes=0, global_pool="")
        dim = backbone.num_features
        heads = next(h for h in (16, 12, 8, 4, 2, 1) if dim % h == 0)
        coarse = min(6, q)

        class Pool(nn.Module):
            def __init__(self):
                super().__init__()
                self.num_heads, self.head_dim, self.num_queries = heads, dim // heads, q
                self.num_coarse, self.branches, self.leaf_dim = coarse, q // coarse, 64
                self.norm = nn.LayerNorm(dim)
                self.kv = nn.Linear(dim, dim * 2)
                self.q_coarse = nn.Parameter(torch.zeros(1, coarse, dim))
                self.trunk_norm = nn.LayerNorm(dim)
                self.q_child = nn.Parameter(torch.zeros(1, coarse, q // coarse, dim))
                self.child_q_norm = nn.LayerNorm(dim)
                self.leaf_norm = nn.LayerNorm(dim)
                self.q_coarse_bias = nn.Parameter(torch.zeros(1, 1, coarse, 1))
                self.q_child_bias = nn.Parameter(torch.zeros(1, 1, q, 1))
                self.leaf_proj_weight = nn.Parameter(torch.empty(q, dim, 64))
                self.leaf_proj_bias = nn.Parameter(torch.zeros(q, 64))

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.backbone = backbone
                self.head_pool = Pool()
                self.head = nn.Linear(q * 64, total)

        model = Model()
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if missing or unexpected:
            raise SystemExit(f"Haruka weights do not fit the model: missing {missing[:5]}, "
                             f"unexpected {unexpected[:5]}")
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = model.eval().to(self.device)
        self.torch = torch
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=self.device).view(1, 3, 1, 1)

    def __call__(self, images: list[np.ndarray]) -> np.ndarray:
        torch = self.torch
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16,
                                              enabled=self.device.startswith("cuda")):
            x = torch.from_numpy(np.stack(images)).to(self.device).float() / 255.0
            x = (x - self.mean) / self.std
            logits = self._forward(x)
        return torch.sigmoid(logits.float()).cpu().numpy()

    def _forward(self, x):
        """haruka_infer.forward_with_tree_introspection, batched, logits only."""
        torch = self.torch
        m, pool = self.model, self.model.head_pool
        feats = m.backbone.forward_features(x)
        if feats.ndim == 4:
            feats = feats.flatten(2).transpose(1, 2)
        B, N, D = feats.shape
        k, v = pool.kv(pool.norm(feats)).chunk(2, dim=-1)
        k = k.view(B, N, pool.num_heads, pool.head_dim).transpose(1, 2)
        v = v.view(B, N, pool.num_heads, pool.head_dim).transpose(1, 2)
        scale = pool.head_dim ** -0.5
        q_c = pool.q_coarse.expand(B, -1, -1).reshape(B, pool.num_coarse, pool.num_heads, pool.head_dim).transpose(1, 2)
        lc = (q_c @ k.transpose(-2, -1)) * scale
        attn_c = torch.softmax(lc, dim=-2) * torch.sigmoid(lc + pool.q_coarse_bias)
        z_coarse = pool.trunk_norm((attn_c @ v).transpose(1, 2).reshape(B, pool.num_coarse, D))
        q_leaf = pool.child_q_norm((z_coarse.unsqueeze(2) + pool.q_child).reshape(B, pool.num_queries, D))
        q_l = q_leaf.view(B, pool.num_queries, pool.num_heads, pool.head_dim).transpose(1, 2)
        ll = (q_l @ k.transpose(-2, -1)) * scale
        attn_l = torch.softmax(ll, dim=-2) * torch.sigmoid(ll + pool.q_child_bias)
        z_child = (attn_l @ v).transpose(1, 2).reshape(B, pool.num_coarse, pool.branches, D)
        z_tree = pool.leaf_norm((z_coarse.unsqueeze(2) + z_child).reshape(B, pool.num_queries, D))
        mass = attn_l.sum(dim=-1).mean(dim=1).unsqueeze(-1)
        z_tree = z_tree * (mass / (mass + 4.0))
        leaf = torch.einsum("bqd,qdf->bqf", z_tree, pool.leaf_proj_weight) + pool.leaf_proj_bias
        return m.head(leaf.reshape(B, -1))

    def row(self, probs: np.ndarray) -> dict:
        """One image's probabilities -> the stored fields."""
        index = self._index()
        rating = max(RATINGS, key=lambda r: probs[index[r]] if r in index else -1)
        keep = {}
        for i in np.flatnonzero(probs >= min(KEEP, ARTIST_KEEP)):
            cat = self.cats[i]
            if cat in ("rating", "year"):
                continue
            if probs[i] >= (ARTIST_KEEP if cat == "artist" else KEEP):
                keep[self.names[i]] = round(float(probs[i]), 3)
        return {"rating": rating, **{t: f"{probs[index[t]]:.3f}" if t in index else "" for t in KEY_TAGS},
                "tags": json.dumps(dict(sorted(keep.items(), key=lambda kv: -kv[1])), ensure_ascii=False)}

    def _index(self):
        if not hasattr(self, "_idx"):
            rating_idx = {self.names[i]: i for i, c in enumerate(self.cats) if c == "rating"}
            self._idx = {t: i for i, t in enumerate(self.names) if t in KEY_TAGS and self.cats[i] == "general"}
            self._idx.update(rating_idx)
        return self._idx


def read_tags(data: Path) -> dict[int, dict]:
    """Image id -> stored row (latest per id) of <data>/tags_haruka.csv; {} without the file."""
    path = Path(data) / OUT_NAME
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as fh:
        return {int(r["id"]): r for r in csv.DictReader(fh) if (r.get("id") or "").isdigit()}


# Expressions for the browser's Expressions filter (web/tag-filters.js has the labels, by key).
# key -> (tags, cutoff). A picture has the expression when any of its tags reaches the cutoff.
# Face shapes (mouth open, eyes shut) are tagged confidently; moods are not, so they use 0.3:
# at 0.5 "angry" matches 30 of 30k images, at 0.3 the group matches about 2,000.
EXPRESSIONS = {
    "smile": ({"smile", "grin", ":d", "light_smile"}, 0.5),
    "closed_mouth": ({"closed_mouth", "expressionless"}, 0.5),
    "open_mouth": ({"open_mouth", ":o"}, 0.5),
    "blush": ({"blush", "nose_blush", "full-face_blush"}, 0.5),
    "closed_eyes": ({"closed_eyes", "^_^"}, 0.5),
    "wink": ({"one_eye_closed", ";d"}, 0.5),
    "tongue": ({"tongue_out", ":p", ":q"}, 0.5),
    "fangs": ({"sharp_teeth", "fang", "fangs", "skin_fang"}, 0.5),
    "sweat": ({"sweat", "sweatdrop", "flying_sweatdrops"}, 0.5),
    "crying": ({"tears", "crying", "crying_with_eyes_open", "tearing_up", "streaming_tears"}, 0.5),
    "angry": ({"angry", "v-shaped_eyebrows", "frown", "furrowed_brow"}, 0.3),
    "sad": ({"sad", "despair"}, 0.3),
    "surprised": ({"surprised", "wide-eyed"}, 0.3),
    "smug": ({"smug", "evil_smile"}, 0.3),
    "pout": ({"pout"}, 0.3),
}


def expressions(tags: dict[str, float]) -> str:
    """{tag: probability} -> the EXPRESSIONS keys it has, space-separated ("" for none)."""
    return " ".join(k for k, (names, cut) in EXPRESSIONS.items()
                    if any(tags.get(t, 0) >= cut for t in names))


def expression_index(data: Path) -> dict[int, str]:
    """Image id -> its expression keys, for every image in <data>/tags_haruka.csv."""
    out = {}
    for i, r in read_tags(data).items():
        try:
            out[i] = expressions(json.loads(r.get("tags") or "{}"))
        except ValueError:
            continue
    return out


# The browser's tag search and the viewer's "All tags" list (web/tag-search.js) read a compact index
# of the tags kept here. Artist guesses are left out (the post's own artist is shown instead), and
# so are ratings and years: they describe the file, not what is drawn.
TAG_CUT = 0.35
INDEX_KINDS = {"general": "g", "character": "c", "copyright": "s"}


def tag_categories(model_dir: Path = MODEL_DIR) -> dict[str, str]:
    """Tag -> its category (general, character, copyright, artist, year, rating), from the
    model's metadata file; {} when the model folder is not here."""
    path = Path(model_dir) / META
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)["tag_to_category"]


def tag_index(sources, categories: dict[str, str], cut: float = TAG_CUT) -> dict:
    """The tags of each image, for the browser. sources: (data folder, image ids to include or
    None for all) pairs. Returns {"cut", "tags": [names, most used first], "kinds": one letter a
    tag (g general, c character, s series), "images": {id: [tag numbers, surest first]}}."""
    per = {}
    for data, ids in sources:
        for i, r in read_tags(data).items():
            if ids is not None and i not in ids:
                continue
            try:
                tags = json.loads(r.get("tags") or "{}")
            except ValueError:
                continue
            per[i] = [t for t, p in sorted(tags.items(), key=lambda kv: -kv[1])
                      if p >= cut and categories.get(t) in INDEX_KINDS and not t.isdigit()]
    used = Counter(t for tags in per.values() for t in tags)
    names = [t for t, _ in sorted(used.items(), key=lambda kv: (-kv[1], kv[0]))]
    number = {t: n for n, t in enumerate(names)}
    return {"cut": cut, "tags": names, "kinds": "".join(INDEX_KINDS[categories[t]] for t in names),
            "images": {str(i): [number[t] for t in tags] for i, tags in sorted(per.items()) if tags}}


def tag_library(data: Path, batch: int = 16, limit: int | None = None, tagger=None) -> dict:
    """Tag the images of <data>/images that tags_haruka.csv lacks (or has from other weights)."""
    data = Path(data)
    path = data / OUT_NAME
    version = model_version() if tagger is None else getattr(tagger, "version", "test")
    done = {i for i, r in read_tags(data).items() if r.get("model") == version}
    image_dir = data / "images"
    images = sorted((p for p in image_dir.iterdir() if p.suffix.lower() in IMAGE_TYPES and p.stem.isdigit()),
                    key=lambda p: int(p.stem)) if image_dir.exists() else []
    todo = [p for p in images if int(p.stem) not in done][:limit]
    counts = {"tagged": 0, "skipped": len(images) - len(todo) if limit is None else len(done), "unreadable": 0}
    print(f"haruka: {len(todo)} images to tag in {data}, {len(done)} already tagged", flush=True)
    if not todo:
        return counts
    tagger = tagger or Haruka()
    new = not path.exists() or not path.stat().st_size
    start = last = time.time()
    with open(path, "a", newline="", encoding="utf-8") as fh, ThreadPoolExecutor(6) as pool:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        if new:
            writer.writeheader()
        chunks = iter([todo[i:i + batch] for i in range(0, len(todo), batch)])
        pending = deque()                     # images load a few batches ahead, not all at once
        for c in chunks:
            pending.append(pool.submit(lambda c=c: [(p, load_image(p)) for p in c]))
            if len(pending) >= PREFETCH:
                break
        while pending:
            chunk = pending.popleft().result()
            nxt = next(chunks, None)
            if nxt is not None:
                pending.append(pool.submit(lambda c=nxt: [(p, load_image(p)) for p in c]))
            ok = [(p, a) for p, a in chunk if a is not None]
            counts["unreadable"] += len(chunk) - len(ok)
            if not ok:
                continue
            probs = tagger([a for _, a in ok])
            for (p, _), pr in zip(ok, probs):
                writer.writerow({"id": int(p.stem), "model": version, **tagger.row(pr)})
                counts["tagged"] += 1
            fh.flush()
            if time.time() - last > 15:
                last = time.time()
                n = counts["tagged"] + counts["unreadable"]
                print(f"haruka: {n}/{len(todo)} ({n / (last - start):.1f} img/s)", flush=True)
    print(f"haruka: {counts['tagged']} tagged, {counts['unreadable']} unreadable -> {path}", flush=True)
    return counts


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="library folder with images/")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=None, help="tag at most this many (a trial run)")
    args = ap.parse_args()
    tag_library(args.data, args.batch, args.limit)


if __name__ == "__main__":
    main()
