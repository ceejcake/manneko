"""Render randomly posed anime heads with exact angles, as training data for pose_net.

Runs inside Blender, like render_heads.py (whose import/shading/camera code it reuses):

    blender -b --python blender/render_synth.py -- --model character.vrm --frames 1200

Differences from render_heads.py (a fixed evaluation grid of a rigid, floating head):
  * poses are sampled at random, with extra weight on side views and strong tilts;
  * the body stays visible, and part of each pose comes from turning the neck and head
    bones, the rest from turning the whole figure (so head and shoulders disagree, as in
    real drawings);
  * random facial expressions (blend shapes) and light direction;
  * transparent background (RGBA), so training can paste any backdrop behind the figure.

The angles written to labels.csv are measured from the posed head bone, in the
estimate_pose.py convention, with the camera aimed at the point between the eyes.
Output: data/synth/<name>/*.png + labels.csv (file, yaw, pitch, roll, cx, cy, eye_px).
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

PROJECT = Path(__file__).resolve().parent.parent   # repo root (this script lives in blender/)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import render_heads as rh  # noqa: E402


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(prog="render_synth.py")
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--name")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--frames", type=int, default=1200)
    ap.add_argument("--res", type=int, default=320)
    ap.add_argument("--focal-scale", type=float, default=3.0)
    ap.add_argument("--frame-eyes", type=float, default=3.4)
    ap.add_argument("--samples", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--stretch", type=float, default=0.0,
                    help="share of frames whose head is randomly squashed or stretched (face proportions)")
    ap.add_argument("--facing", default="auto")
    ap.add_argument("--shading", default="flat")
    ap.add_argument("--outline", type=float, default=0.012)
    ap.add_argument("--no-outline", action="store_true")
    ap.add_argument("--background", default="1,1,1")
    a = ap.parse_args(argv)
    a.hide = ""
    return a


def humanoid_bone(arm, name: str):
    """Pose bone for a VRM humanoid bone name ('head', 'neck'), via the add-on's mapping or by name."""
    ext = getattr(arm.data, "vrm_addon_extension", None)
    try:
        node = getattr(ext.vrm1.humanoid.human_bones, name).node.bone_name
        if node and node in arm.pose.bones:
            return arm.pose.bones[node]
    except AttributeError:
        pass
    try:
        for hb in ext.vrm0.humanoid.human_bones:
            if hb.bone == name and hb.node.bone_name in arm.pose.bones:
                return arm.pose.bones[hb.node.bone_name]
    except AttributeError:
        pass
    for pb in arm.pose.bones:
        if pb.name.lower().endswith(name) or f"_{name}" in pb.name.lower():
            return pb
    return None


def sample_target(rng: random.Random) -> tuple[float, float, float]:
    yaw = rng.uniform(-105, 105) if rng.random() < 0.7 else max(-105, min(105, rng.gauss(0, 30)))
    pitch = rng.uniform(-65, 65) if rng.random() < 0.4 else max(-65, min(65, rng.gauss(0, 18)))
    roll = max(-40, min(40, rng.gauss(0, 12)))
    return yaw, pitch, roll


def sample_head_part(rng: random.Random) -> tuple[float, float, float]:
    """The share of the pose that comes from the neck (the body supplies the rest)."""
    if rng.random() < 0.25:
        return 0.0, 0.0, 0.0
    return rng.uniform(-50, 50), rng.uniform(-30, 30), rng.uniform(-15, 15)


def cv_to_world_rot(r_cv: np.ndarray) -> Matrix:
    return Matrix((rh.CV_TO_WORLD @ r_cv @ rh.CV_TO_WORLD.T).tolist())


def about(point: Vector, rot3: Matrix) -> Matrix:
    return Matrix.Translation(point) @ rot3.to_4x4() @ Matrix.Translation(-point)


def angles_from_cv(r: np.ndarray) -> tuple[float, float, float]:
    """Inverse of render_heads.angles_to_rotation: R = Ry(-yaw) Rx(-pitch) Rz(roll)."""
    pitch = math.asin(max(-1.0, min(1.0, r[1, 2])))
    yaw = -math.atan2(r[0, 2], r[2, 2])
    roll = math.atan2(r[1, 0], r[1, 1])
    return math.degrees(yaw), math.degrees(pitch), math.degrees(roll)


def set_expression(meshes, rng: random.Random) -> None:
    for obj in meshes:
        keys = getattr(obj.data, "shape_keys", None)
        if not keys:
            continue
        blocks = [k for k in keys.key_blocks if k.name != "Basis"]
        for k in blocks:
            k.value = 0.0

        def pick(words, prob, lo=0.3, hi=1.0):
            skip = ("neutral", "natural", "hide", "iris", "highlight", "extra", "_ha_", "no_hilight", "look_")
            pool = [k for k in blocks if any(w in k.name.lower() for w in words)
                    and not any(w in k.name.lower() for w in skip)]
            if pool and rng.random() < prob:
                rng.choice(pool).value = rng.uniform(lo, hi)

        if rng.random() < 0.3:
            pick(("fcl_all_", "face_"), 1.0)
        else:
            pick(("fcl_mth_", "lip_", "mouth_", "mouse_"), 0.55)
            pick(("fcl_eye_", "eye_close", "eye_smile", "blink"), 0.3)
            pick(("fcl_brw_", "eye_brow"), 0.3)


def head_frame(args):
    """model_frame, with a fallback for rigs without eye bones: place the eyes from the head mesh."""
    if rh.find_eyes() is None:
        heads = [o for o in rh.mesh_objects() if o.name.lower() in ("head", "face")]
        if heads:
            lo, hi = rh.bbox_world(heads)
            pivot = Vector(((lo.x + hi.x) / 2, lo.y + 0.25 * (hi.y - lo.y), lo.z + 0.42 * (hi.z - lo.z)))
            eye_dist = (hi.x - lo.x) / 2.4
            print(f"No eye bones: eyes placed from the head mesh, eye distance {eye_dist:.4f}")
            return pivot, eye_dist, 0.0
    return rh.model_frame(args)


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    rh.clear_scene()
    rh.import_model(args.model)
    name = args.name or args.model.stem
    out = (args.out or PROJECT / "data" / "synth" / name).resolve()
    out.mkdir(parents=True, exist_ok=True)
    for obj in list(bpy.context.scene.objects):
        if obj.type in ("CAMERA", "LIGHT"):
            bpy.data.objects.remove(obj, do_unlink=True)
    meshes = [o for o in rh.mesh_objects() if not o.hide_render]
    pivot, eye_dist, face_rot = head_frame(args)

    roots = [o for o in bpy.context.scene.objects if o.parent is None]
    if face_rot:
        turn = about(pivot, Matrix.Rotation(face_rot, 3, "Z"))
        for obj in roots:
            obj.matrix_world = turn @ obj.matrix_world
    bpy.context.view_layer.update()
    rest = {o.name: o.matrix_world.copy() for o in roots}

    rh.apply_look(meshes, args, eye_dist)
    cam, distance = rh.setup_render(args, pivot, eye_dist)
    scene = bpy.context.scene
    scene.render.film_transparent = True
    scene.render.image_settings.color_mode = "RGBA"
    rh.check_convention(cam, pivot, distance, eye_dist, args)
    sun = bpy.data.objects["key"]

    arm = next((o for o in scene.objects if o.type == "ARMATURE"), None)
    head = humanoid_bone(arm, "head") if arm else None
    neck = humanoid_bone(arm, "neck") if arm else None
    if head is None:
        print("No head bone: poses are rigid only.")
    else:
        print(f"Head bone {head.name}, neck bone {neck.name if neck else None}")
        arm_rest = arm.matrix_world.copy()           # after the facing turn
        arm_rot = arm_rest.to_3x3().normalized()
        head_rest_local = head.bone.matrix_local.copy()
        head_rest_world = arm_rest @ head_rest_local
        neck_rest_local = neck.bone.matrix_local.copy() if neck else None

    if arm is not None:
        # Lower the T-pose arms so they stop covering the face in side views.
        for bone_name, angle in (("leftUpperArm", 72.0), ("rightUpperArm", -72.0)):
            pb = humanoid_bone(arm, bone_name)
            if pb is not None:
                joint = pb.bone.matrix_local.to_translation()
                pb.matrix = about(joint, Matrix.Rotation(math.radians(angle), 3, "Y")) @ pb.bone.matrix_local
                bpy.context.view_layer.update()

    f_px = args.focal_scale * args.res
    eye_px = f_px * eye_dist / distance
    roots = [o for o in roots if o.name in rest]
    with open(out / "labels.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["file", "yaw", "pitch", "roll", "cx", "cy", "eye_px"])
        for i in range(args.frames):
            target = sample_target(rng)
            r_t = rh.angles_to_rotation(*target)
            part = sample_head_part(rng) if head is not None else (0.0, 0.0, 0.0)
            r_h = rh.angles_to_rotation(*part)
            r_b = r_t @ r_h.T
            body = about(pivot, cv_to_world_rot(r_b))
            eye_world = pivot.copy()
            if head is not None:
                # Rotations in the armature's own axes, applied about the joints.
                rh_world = cv_to_world_rot(r_h)
                rh_arm = arm_rot.inverted() @ rh_world @ arm_rot
                q_full = rh_arm.to_quaternion()
                head_pos = head_rest_local.to_translation()
                new_head_pos = head_pos
                if neck is not None:
                    q_half = Matrix.Identity(3).to_quaternion().slerp(q_full, 0.5)
                    neck_pos = neck_rest_local.to_translation()
                    neck_m = about(neck_pos, q_half.to_matrix())
                    neck.matrix = neck_m @ neck_rest_local
                    bpy.context.view_layer.update()
                    new_head_pos = neck_m @ head_pos
                head_m = Matrix.Translation(new_head_pos) @ q_full.to_matrix().to_4x4() @ Matrix.Translation(-head_pos)
                head.matrix = head_m @ head_rest_local
                # Drawn faces vary in proportion far more than these models do, and a short
                # face is easy to mistake for a raised one. Squash or stretch the head along
                # the bone's own axes (Y = up the head) so proportion stops predicting pitch.
                if rng.random() < args.stretch:
                    stretch = (rng.uniform(0.9, 1.13), rng.uniform(0.76, 1.1), rng.uniform(0.9, 1.13))
                else:
                    stretch = (1.0, 1.0, 1.0)
                head.scale = stretch
                bpy.context.view_layer.update()
                # Where the point between the eyes ends up: fixed in the head bone's own space.
                eye_world = arm_rest @ head.matrix @ head_rest_local.inverted() @ arm_rest.inverted() @ pivot
            for obj in roots:
                obj.matrix_world = body @ rest[obj.name]
            eye_world = body @ eye_world
            # Aim the camera at the eyes, with a small random offset so the head is not always centred.
            off = Vector((rng.uniform(-0.4, 0.4) * eye_dist, 0, rng.uniform(-0.4, 0.4) * eye_dist))
            cam.location = eye_world + off + Vector((0, -distance, 0))
            sun.rotation_euler = (math.radians(rng.uniform(30, 80)), 0, math.radians(rng.uniform(-70, 70)))
            set_expression(meshes, rng)
            bpy.context.view_layer.update()

            if head is not None:
                posed = (arm.matrix_world @ head.matrix).to_3x3().normalized()
                delta = np.array(posed @ head_rest_world.to_3x3().normalized().inverted())
                r_cv = rh.CV_TO_WORLD.T @ delta @ rh.CV_TO_WORLD
            else:
                r_cv = r_t
            yaw, pitch, roll = angles_from_cv(r_cv)
            cx = args.res / 2 - off.x / eye_dist * eye_px
            cy = args.res / 2 + off.z / eye_dist * eye_px
            fname = f"{i:05d}.png"
            scene.render.filepath = str(out / fname)
            bpy.ops.render.render(write_still=True)
            writer.writerow([fname, round(yaw, 3), round(pitch, 3), round(roll, 3), round(cx, 2), round(cy, 2),
                             round(eye_px, 3)])
            fh.flush()
            if i < 5 or i % 100 == 0:
                err = max(abs(a - b) for a, b in zip((yaw, pitch, roll), target))
                print(f"[{i + 1}/{args.frames}] target {tuple(round(v, 1) for v in target)} measured "
                      f"{yaw:.1f} {pitch:.1f} {roll:.1f} (diff {err:.2f})", flush=True)
    print(f"{args.frames} frames -> {out}")


if __name__ == "__main__":
    main()
