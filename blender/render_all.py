"""Render every head model in a folder with Blender, then evaluate all render sets.

    python blender/render_all.py                       # every .vrm/.fbx/.glb in models/
    python blender/render_all.py C:\\Users\\me\\Downloads   # or any folders / files
    python blender/render_all.py --rerender            # render models again even if already done

Each model goes to data/renders/<file name>/; models that already have a labels.csv are
skipped. Extra options after "--" are passed to render_heads.py, e.g. -- --hide "".
Blender is found from --blender, the BLENDER environment variable, or the usual install folders.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parent   # repo root
MODEL_EXTS = {".vrm", ".fbx", ".glb", ".gltf"}
BLENDER_GUESSES = [
    r"C:\Program Files (x86)\Steam\steamapps\common\Blender\blender.exe",
    *sorted(Path(r"C:\Program Files\Blender Foundation").glob("Blender*/blender.exe"), reverse=True),
]


def file_hash(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def find_blender(given: str | None) -> str:
    for cand in (given, os.environ.get("BLENDER"), shutil.which("blender"), *map(str, BLENDER_GUESSES)):
        if cand and Path(cand).exists():
            return cand
    raise SystemExit("Blender not found. Pass --blender path\\to\\blender.exe or set BLENDER.")


def main() -> None:
    argv = sys.argv[1:]
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    argv = argv[:argv.index("--")] if "--" in argv else argv
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="*", type=Path, default=[PROJECT / "models"],
                    help="model files or folders (default: models/)")
    ap.add_argument("--blender", help="path to blender.exe")
    ap.add_argument("--rerender", action="store_true", help="render again even if data/renders/<name> exists")
    ap.add_argument("--no-eval", action="store_true", help="only render")
    args = ap.parse_args(argv)

    models = []
    for p in args.inputs:
        if p.is_dir():
            models += sorted(f for f in p.iterdir() if f.suffix.lower() in MODEL_EXTS)
        elif p.suffix.lower() in MODEL_EXTS and p.exists():
            models.append(p)
        else:
            print(f"Skipping {p} (not a model file or folder)")
    if not models:
        raise SystemExit("No .vrm/.fbx/.glb models found. Put them in models/ or pass a folder.")

    blender = find_blender(args.blender)
    failed = []
    # Same file under another name would be counted twice in the summary.
    rendered = {f.read_text().strip(): f.parent.name
                for f in (PROJECT / "data" / "renders").glob("*/model_sha256.txt")}
    for i, model in enumerate(models, 1):
        out = PROJECT / "data" / "renders" / model.stem
        digest = file_hash(model)
        if rendered.get(digest, model.stem) != model.stem:
            print(f"[{i}/{len(models)}] {model.name}: same file as {rendered[digest]}, skipping")
            continue
        if (out / "labels.csv").exists() and not args.rerender:
            out.joinpath("model_sha256.txt").write_text(digest)
            print(f"[{i}/{len(models)}] {model.name}: already rendered, skipping")
            continue
        print(f"[{i}/{len(models)}] {model.name}: rendering ...", flush=True)
        cmd = [blender, "-b", "--python", str(HERE / "render_heads.py"), "--",
               "--model", str(model), *extra]
        proc = subprocess.run(cmd, capture_output=True, text=True, errors="replace")
        log = proc.stdout + proc.stderr
        out.mkdir(parents=True, exist_ok=True)
        (out / "render_log.txt").write_text(log, encoding="utf-8")
        for line in log.splitlines():
            if "[ok]" in line or "FAIL" in line or "Eye bones" in line or "No eye bones" in line:
                print("   " + line.strip())
        if proc.returncode == 0 and (out / "labels.csv").exists():
            (out / "model_sha256.txt").write_text(digest)
            rendered[digest] = model.stem
        if proc.returncode != 0 or not (out / "labels.csv").exists():
            failed.append(model.name)
            tail = "\n".join(log.splitlines()[-8:])
            print(f"   FAILED - see {out / 'render_log.txt'}\n{tail}")

    if failed:
        print(f"\nFailed: {', '.join(failed)}")
    if not args.no_eval:
        print("\nEvaluating every render set ...", flush=True)
        subprocess.run([sys.executable, "-m", "manneko.eval.eval_renders"], cwd=PROJECT)


if __name__ == "__main__":
    main()
