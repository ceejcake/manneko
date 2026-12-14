"""Render a 3D anime head over a yaw x pitch x roll grid as ground truth for estimate_pose.py.

Runs inside Blender (tested with 5.2):

    blender -b --python blender/render_heads.py -- --model path/to/character.vrm
    blender -b scene.blend --python blender/render_heads.py --          # model already in the .blend
    blender -b --python blender/render_heads.py -- --placeholder        # built-in test head, no model needed

Writes data/renders/<name>/*.png, labels.csv (file, yaw, pitch, roll) and check/ with one
frame per axis (yaw +30, pitch +30, roll +30) to confirm the sign convention by eye.

Angles use the estimate_pose.py convention (relative to the camera, degrees):
    yaw > 0 = face turned toward image right, pitch > 0 = looking up, roll > 0 = clockwise.
The head is rotated rigidly about the midpoint between the eyes with exactly the rotation
estimate_pose.angles_to_rotation(yaw, pitch, roll) gives, and the camera is a pinhole with
focal length focal_scale * max(width, height) pixels, the same camera estimate_pose assumes.
Before rendering, the script projects test points through both Blender's camera and
estimate_pose's maths and stops if they disagree.

VRM needs the "VRM format" add-on (Blender extensions: "VRM Add-on for Blender").
FBX and glTF/GLB load with Blender's built-in importers.
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import re
import sys
from pathlib import Path

import bpy
import bmesh
import numpy as np
from bpy_extras.object_utils import world_to_camera_view
from mathutils import Matrix, Vector

PROJECT = Path(__file__).resolve().parent.parent   # repo root (this script lives in blender/)

# Head-frame axes of estimate_pose (OpenCV: x = image right, y = down, z = away from viewer)
# expressed in Blender world axes, for a head facing -Y with the camera on the -Y side.
CV_TO_WORLD = np.array([[1, 0, 0],
                        [0, 0, 1],
                        [0, -1, 0]], dtype=np.float64)


# ---------------------------------------------------------------------------
# Angle maths (same as estimate_pose.angles_to_rotation, without scipy)
# ---------------------------------------------------------------------------

def _rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def angles_to_rotation(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """Head->camera rotation in OpenCV axes; scipy's intrinsic "YXZ" of (-yaw, -pitch, roll)."""
    r = math.radians
    return _ry(r(-yaw)) @ _rx(r(-pitch)) @ _rz(r(roll))


def world_transform(yaw: float, pitch: float, roll: float, pivot: Vector) -> Matrix:
    """World-space matrix that turns a frontal head (facing -Y) to the given angles about pivot."""
    rw = CV_TO_WORLD @ angles_to_rotation(yaw, pitch, roll) @ CV_TO_WORLD.T
    m = Matrix([list(row) + [0.0] for row in rw] + [[0, 0, 0, 1]])
    return Matrix.Translation(pivot) @ m @ Matrix.Translation(-pivot)


# ---------------------------------------------------------------------------
# Scene setup
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(prog="render_heads.py", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, help=".vrm / .fbx / .glb / .gltf (omit to use the open .blend)")
    ap.add_argument("--placeholder", action="store_true", help="build a simple procedural test head")
    ap.add_argument("--name", help="output folder name (default: model file name)")
    ap.add_argument("-o", "--out", type=Path, help="output folder (default: data/renders/<name>)")
    ap.add_argument("--res", type=int, default=512, help="square image size in pixels")
    ap.add_argument("--focal-scale", type=float, default=3.0, help="must match estimate_pose --focal-scale")
    ap.add_argument("--frame-eyes", type=float, default=2.5,
                    help="half the image height, in eye distances (bigger = smaller head)")
    ap.add_argument("--yaw-max", type=float, default=90)
    ap.add_argument("--yaw-step", type=float, default=15)
    ap.add_argument("--pitch-max", type=float, default=60)
    ap.add_argument("--pitch-step", type=float, default=15)
    ap.add_argument("--roll-frames", type=int, default=40,
                    help="extra frames at random grid yaw/pitch with a random roll")
    ap.add_argument("--roll-max", type=float, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--facing", choices=["auto", "-Y", "+Y", "-X", "+X"], default="auto",
                    help="direction the imported face points (auto: from the eye bones' L/R names)")
    ap.add_argument("--hide", default="body",
                    help="comma-separated name patterns of meshes to hide (default hides the VRoid "
                         "'Body' mesh so shoulders never cover the face); '' keeps everything")
    ap.add_argument("--shading", choices=["flat", "keep"], default="flat",
                    help="flat = unlit base colour + one cel-shadow step; keep = the model's own materials")
    ap.add_argument("--no-outline", action="store_true")
    ap.add_argument("--outline", type=float, default=0.012, help="outline width in eye distances")
    ap.add_argument("--background", default="1,1,1", help="background colour as r,g,b in 0..1")
    ap.add_argument("--samples", type=int, default=16, help="EEVEE render samples")
    ap.add_argument("--check-only", action="store_true", help="only render the three axis-check frames")
    return ap.parse_args(argv)


def clear_scene() -> None:
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)


def enable_vrm_addon() -> bool:
    if "vrm" in dir(bpy.ops.import_scene):
        return True
    import addon_utils
    for mod in addon_utils.modules():
        if "vrm" in mod.__name__.lower():
            # default_set=True also creates the add-on's preferences, which the VRM importer reads.
            addon_utils.enable(mod.__name__, default_set=True)
    return "vrm" in dir(bpy.ops.import_scene)


def import_model(path: Path) -> None:
    ext = path.suffix.lower()
    if ext == ".vrm":
        if not enable_vrm_addon():
            raise SystemExit("VRM import needs the 'VRM Add-on for Blender'. Install it from "
                             "Edit > Preferences > Get Extensions (search 'VRM'), or export FBX/GLB instead.")
        bpy.ops.import_scene.vrm(filepath=str(path))
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(path))
    elif ext in (".glb", ".gltf"):
        bpy.ops.import_scene.gltf(filepath=str(path))
    else:
        raise SystemExit(f"Unsupported model type: {path}")


def find_eyes() -> tuple[Vector, Vector] | None:
    """World positions of the character's (left, right) eye bones, if the rig has them."""
    side_l = re.compile(r"(^|[_.\s-])(l|left)([_.\s-]|$)|^left", re.I)
    side_r = re.compile(r"(^|[_.\s-])(r|right)([_.\s-]|$)|^right", re.I)
    for arm in (o for o in bpy.context.scene.objects if o.type == "ARMATURE"):
        found = {}
        for bone in arm.data.bones:
            n = bone.name
            if "eye" not in n.lower() or re.search(r"brow|lid|lash|highlight|ctrl|target", n, re.I):
                continue
            for side, rx in (("L", side_l), ("R", side_r)):
                if rx.search(n) and side not in found:
                    found[side] = arm.matrix_world @ bone.head_local
        if len(found) == 2:
            return found["L"], found["R"]
    return None


def mesh_objects() -> list:
    return [o for o in bpy.context.scene.objects if o.type == "MESH"]


def bbox_world(objs) -> tuple[Vector, Vector]:
    pts = [o.matrix_world @ Vector(c) for o in objs for c in o.bound_box]
    lo = Vector([min(p[i] for p in pts) for i in range(3)])
    hi = Vector([max(p[i] for p in pts) for i in range(3)])
    return lo, hi


def model_frame(args) -> tuple[Vector, float, float]:
    """(pivot, eye distance, rotation about Z that makes the face point to -Y)."""
    facing_rot = {"-Y": 0.0, "+Y": math.pi, "+X": -math.pi / 2, "-X": math.pi / 2}
    eyes = find_eyes()
    if eyes:
        left, right = eyes
        pivot, scale = (left + right) / 2, (left - right).length
        # VRoid eye bones sit near the nose, much closer than the drawn eyes; when there is a
        # face mesh, size the frame from its width instead (anime face ~2.4 eye distances wide).
        faces = [o for o in mesh_objects() if "face" in o.name.lower() and not o.hide_render]
        if faces:
            lo, hi = bbox_world(faces)
            width = max(hi.x - lo.x, hi.y - lo.y)
            scale = max(scale, width / 2.4)
        if args.facing == "auto":
            # Facing -Y, the character's left eye is on image right (+X).
            d = left - right
            # Rotation about Z that maps d onto +X.
            rot = -math.atan2(d.y, d.x)
            rot = round(rot / (math.pi / 2)) * (math.pi / 2)
        else:
            rot = facing_rot[args.facing]
        print(f"Eye bones found: eye distance {scale:.4f}, face rotated {math.degrees(rot):+.0f} deg about Z")
        return pivot, scale, rot
    # No eye bones: guess from the bounding box (head is the top of the model).
    lo, hi = bbox_world(mesh_objects())
    height = hi.z - lo.z
    head = 0.25 * height if height > 3 * max(hi.x - lo.x, hi.y - lo.y) else 0.6 * height
    pivot = Vector(((lo.x + hi.x) / 2, (lo.y + hi.y) / 2, hi.z - 0.45 * head))
    scale = 0.35 * head
    rot = facing_rot["-Y" if args.facing == "auto" else args.facing]
    print(f"No eye bones found: guessed pivot {tuple(round(v, 3) for v in pivot)} and eye distance "
          f"{scale:.4f} from the bounding box; check the frames in check/.")
    return pivot, scale, rot


# ---------------------------------------------------------------------------
# Placeholder head (cv head frame, eye distance = 1, matches the default template layout)
# ---------------------------------------------------------------------------

HEAD_C = np.array([0.0, 0.25, 0.9])
HEAD_R = np.array([1.2, 1.35, 1.15])


def _taper(y):
    t = np.clip((y - 0.45) / (HEAD_C[1] + HEAD_R[1] - 0.45), 0, 1)
    return 1 - 0.55 * t


def _surface_z(x, y):
    u = x / (HEAD_R[0] * _taper(y))
    v = (y - HEAD_C[1]) / HEAD_R[1]
    return HEAD_C[2] - HEAD_R[2] * math.sqrt(max(0.0, 1 - u * u - v * v))


def _flat_material(name, rgb):
    mat = bpy.data.materials.new(name)
    mat.diffuse_color = (*rgb, 1.0)
    mat["placeholder"] = True
    return mat


def _make_object(name, verts_cv, faces, mat, origin, s, no_outline=False):
    mesh = bpy.data.meshes.new(name)
    world = [tuple(origin + s * (CV_TO_WORLD @ np.asarray(v))) for v in verts_cv]
    mesh.from_pydata(world, [], faces)
    mesh.update()
    mesh.materials.append(mat)
    for p in mesh.polygons:
        p.use_smooth = True
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    if no_outline:
        obj["no_outline"] = True
    return obj


def _ellipsoid(c, r, keep=None, taper=False, rings=32, segs=48):
    verts, idx = [], {}
    for i in range(rings + 1):
        th = math.pi * i / rings
        for j in range(segs):
            ph = 2 * math.pi * j / segs
            v = np.array([math.sin(th) * math.cos(ph), -math.cos(th), math.sin(th) * math.sin(ph)])
            p = c + r * v
            if taper:
                p[0] *= _taper(p[1])
            idx[i, j] = len(verts)
            verts.append(p)
    faces = []
    for i in range(rings):
        for j in range(segs):
            q = [idx[i, j], idx[i, (j + 1) % segs], idx[i + 1, (j + 1) % segs], idx[i + 1, j]]
            if keep is None or all(keep(verts[k]) for k in q):
                faces.append(q)
    return verts, faces


def _decal(cx, cy, rx, ry, eps, n=28):
    """Elliptical disc lying on the head surface (in front of it by eps)."""
    pts = [(cx, cy)] + [(cx + rx * math.cos(2 * math.pi * k / n), cy + ry * math.sin(2 * math.pi * k / n))
                        for k in range(n)]
    verts = [np.array([x, y, _surface_z(x, y) - eps]) for x, y in pts]
    faces = [(0, 1 + k, 1 + (k + 1) % n) for k in range(n)]
    return verts, faces


def build_placeholder() -> None:
    s, origin = 0.065, np.array([0.0, 0.0, 1.5])  # eye distance 6.5 cm, eyes 1.5 m up
    skin = _flat_material("skin", (1.0, 0.86, 0.78))
    hair = _flat_material("hair", (0.45, 0.28, 0.2))
    white = _flat_material("white", (1, 1, 1))
    iris = _flat_material("iris", (0.15, 0.25, 0.6))
    dark = _flat_material("dark", (0.08, 0.05, 0.05))
    mouth = _flat_material("mouth", (0.55, 0.15, 0.15))
    _make_object("head", *_ellipsoid(HEAD_C, HEAD_R, taper=True), skin, origin, s)
    hc, hr = HEAD_C + [0, -0.12, 0.12], HEAD_R * [1.1, 1.08, 1.1]
    _make_object("hair", *_ellipsoid(hc, hr, keep=lambda p: p[1] < -0.62 or p[2] > 0.95), hair, origin, s)
    for side in (-1, 1):
        x = 0.5 * side
        _make_object(f"sclera{side}", *_decal(x, 0.03, 0.30, 0.26, 0.01), white, origin, s, True)
        _make_object(f"iris{side}", *_decal(x - 0.03 * side, 0.06, 0.17, 0.23, 0.02), iris, origin, s, True)
        _make_object(f"pupil{side}", *_decal(x - 0.03 * side, 0.1, 0.07, 0.1, 0.025), dark, origin, s, True)
        _make_object(f"shine{side}", *_decal(x - 0.08 * side, -0.02, 0.05, 0.05, 0.03), white, origin, s, True)
        _make_object(f"lash{side}", *_decal(x + 0.02 * side, -0.22, 0.34, 0.05, 0.03), dark, origin, s, True)
        _make_object(f"brow{side}", *_decal(x, -0.55, 0.22, 0.04, 0.01), hair, origin, s, True)
    _make_object("nose", *_decal(0.03, 0.55, 0.035, 0.02, 0.01), mouth, origin, s, True)
    _make_object("mouth", *_decal(0.0, 1.0, 0.16, 0.05, 0.01), mouth, origin, s, True)
    bpy.context.scene["placeholder_frame"] = (*origin, s)


# ---------------------------------------------------------------------------
# Look: flat cel shading + inverted-hull outline
# ---------------------------------------------------------------------------

def _base_of(mat):
    """(image or None, rgba factor, use_alpha) for a material, VRM/MToon-aware."""
    image, color, use_alpha = None, list(mat.diffuse_color), True
    if mat.get("placeholder"):
        return None, color, False
    try:
        mt = mat.vrm_addon_extension.mtoon1
        if mt.enabled:
            image = mt.pbr_metallic_roughness.base_color_texture.index.source
            color = list(mt.pbr_metallic_roughness.base_color_factor)
            use_alpha = mt.alpha_mode != "OPAQUE"
    except AttributeError:
        pass
    if image is None and mat.node_tree:
        imgs = [n for n in mat.node_tree.nodes if n.type == "TEX_IMAGE" and n.image]
        bad = re.compile(r"normal|shade|emiss|rim|matcap|outline|sphere|mask|rough|metal", re.I)
        good = re.compile(r"lit|base|main|diffuse|color|colour|albedo|tex", re.I)
        ranked = sorted(imgs, key=lambda n: (bool(bad.search(n.image.name + n.label)),
                                             not good.search(n.image.name + n.label)))
        image = ranked[0].image if ranked else None
        for n in mat.node_tree.nodes:
            if n.type == "BSDF_PRINCIPLED":
                if image is None:
                    color = list(n.inputs["Base Color"].default_value)
                break
    if getattr(mat, "blend_method", "") == "OPAQUE" and image is not None and image.name.lower().startswith("body"):
        use_alpha = False
    return image, color, use_alpha


def _set_dithered(mat):
    for attr, val in (("surface_render_method", "DITHERED"), ("blend_method", "HASHED")):
        try:
            setattr(mat, attr, val)
            return
        except (AttributeError, TypeError):
            pass


def flat_material(src):
    image, color, use_alpha = _base_of(src)
    mat = bpy.data.materials.new(f"flat_{src.name}")
    if mat.node_tree is None:
        mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    mult = nt.nodes.new("ShaderNodeVectorMath")
    mult.operation = "MULTIPLY"
    # Cel shading: one hard shadow step from the key light.
    diff = nt.nodes.new("ShaderNodeBsdfDiffuse")
    to_rgb = nt.nodes.new("ShaderNodeShaderToRGB")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.interpolation = "CONSTANT"
    ramp.color_ramp.elements[0].color = (0.72, 0.68, 0.74, 1)
    ramp.color_ramp.elements[1].position = 0.12
    ramp.color_ramp.elements[1].color = (1, 1, 1, 1)
    nt.links.new(diff.outputs[0], to_rgb.inputs[0])
    nt.links.new(to_rgb.outputs["Color"], ramp.inputs[0])
    nt.links.new(ramp.outputs["Color"], mult.inputs[1])
    alpha_socket = None
    if image is not None:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = image
        tint = nt.nodes.new("ShaderNodeVectorMath")
        tint.operation = "MULTIPLY"
        tint.inputs[1].default_value = color[:3]
        nt.links.new(tex.outputs["Color"], tint.inputs[0])
        nt.links.new(tint.outputs[0], mult.inputs[0])
        if use_alpha:
            alpha_socket = tex.outputs["Alpha"]
    else:
        mult.inputs[0].default_value = color[:3]
    nt.links.new(mult.outputs[0], emit.inputs["Color"])
    if alpha_socket is not None or (len(color) > 3 and color[3] < 0.999):
        mix = nt.nodes.new("ShaderNodeMixShader")
        transp = nt.nodes.new("ShaderNodeBsdfTransparent")
        if alpha_socket is not None:
            nt.links.new(alpha_socket, mix.inputs["Fac"])
        else:
            mix.inputs["Fac"].default_value = color[3]
        nt.links.new(transp.outputs[0], mix.inputs[1])
        nt.links.new(emit.outputs[0], mix.inputs[2])
        nt.links.new(mix.outputs[0], out.inputs["Surface"])
        _set_dithered(mat)
    else:
        nt.links.new(emit.outputs[0], out.inputs["Surface"])
    return mat


def outline_material():
    mat = bpy.data.materials.new("outline")
    if mat.node_tree is None:
        mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    emit = nt.nodes.new("ShaderNodeEmission")
    emit.inputs["Color"].default_value = (0.05, 0.03, 0.03, 1)
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(emit.outputs[0], out.inputs["Surface"])
    mat.use_backface_culling = True
    return mat


def apply_look(objs, args, eye_dist: float) -> None:
    if args.shading == "flat":
        cache = {}
        for obj in objs:
            for slot in obj.material_slots:
                if slot.material is not None:
                    if slot.material.name not in cache:
                        cache[slot.material.name] = flat_material(slot.material)
                    slot.material = cache[slot.material.name]
            for mod in list(obj.modifiers):  # MToon outline modifiers reference the old materials
                if "outline" in mod.name.lower():
                    obj.modifiers.remove(mod)
    if args.no_outline:
        return
    ol = outline_material()
    for obj in objs:
        if obj.get("no_outline") or not obj.data.polygons:
            continue
        obj.data.materials.append(ol)
        mod = obj.modifiers.new("render_outline", "SOLIDIFY")
        mod.thickness = args.outline * eye_dist
        mod.offset = 1.0
        mod.use_flip_normals = True
        mod.use_rim = False
        mod.material_offset = len(obj.material_slots) - 1


def setup_render(args, pivot: Vector, eye_dist: float):
    scene = bpy.context.scene
    for engine in ("BLENDER_EEVEE", "BLENDER_EEVEE_NEXT"):
        try:
            scene.render.engine = engine
            break
        except TypeError:
            continue
    try:
        scene.eevee.taa_render_samples = args.samples
    except AttributeError:
        pass
    scene.render.resolution_x = scene.render.resolution_y = args.res
    scene.render.resolution_percentage = 100
    scene.render.pixel_aspect_x = scene.render.pixel_aspect_y = 1
    scene.render.film_transparent = False
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"

    bg = [float(v) for v in args.background.split(",")]
    world = bpy.data.worlds.new("plain")
    if world.node_tree is None:
        world.use_nodes = True
    world.node_tree.nodes["Background"].inputs["Color"].default_value = (*bg, 1)
    world.node_tree.nodes["Background"].inputs["Strength"].default_value = 1.0
    scene.world = world

    # Pinhole camera with f = focal_scale * max(w, h) pixels, looking along +Y at the pivot.
    cam_data = bpy.data.cameras.new("render_cam")
    cam_data.sensor_fit = "AUTO"
    cam_data.sensor_width = 36.0
    cam_data.lens = args.focal_scale * cam_data.sensor_width
    distance = 2 * args.focal_scale * args.frame_eyes * eye_dist
    cam_data.clip_start = distance * 0.01
    cam_data.clip_end = distance * 100
    cam = bpy.data.objects.new("render_cam", cam_data)
    scene.collection.objects.link(cam)
    cam.location = pivot + Vector((0, -distance, 0))
    cam.rotation_euler = (math.pi / 2, 0, 0)
    scene.camera = cam

    sun_data = bpy.data.lights.new("key", "SUN")
    sun_data.energy = 3.0
    sun = bpy.data.objects.new("key", sun_data)
    scene.collection.objects.link(sun)
    # Light comes from the viewer's upper left, a little in front.
    sun.rotation_euler = (math.radians(60), 0, math.radians(-35))
    return cam, distance


# ---------------------------------------------------------------------------
# Convention check: Blender's camera vs estimate_pose's maths
# ---------------------------------------------------------------------------

def project_cv(p_head, yaw, pitch, roll, distance, eye_dist, res, focal_scale):
    """Pixel position of a head-frame point (eye-distance units) as estimate_pose models it."""
    pc = angles_to_rotation(yaw, pitch, roll) @ (np.asarray(p_head) * eye_dist) + [0, 0, distance]
    f = focal_scale * res
    return np.array([f * pc[0] / pc[2] + res / 2, f * pc[1] / pc[2] + res / 2])


def project_blender(p_head, yaw, pitch, roll, pivot, cam, eye_dist, res):
    rest = pivot + Vector(CV_TO_WORLD @ (np.asarray(p_head) * eye_dist))
    world = world_transform(yaw, pitch, roll, pivot) @ rest
    v = world_to_camera_view(bpy.context.scene, cam, world)
    return np.array([v.x * res, (1 - v.y) * res])


def check_convention(cam, pivot, distance, eye_dist, args) -> None:
    bpy.context.view_layer.update()
    pts = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, -1), (-0.8, 1.4, 0.2), (0.5, -0.5, 0.1)]
    worst = 0.0
    rng = random.Random(1)
    for _ in range(50):
        a = (rng.uniform(-90, 90), rng.uniform(-60, 60), rng.uniform(-40, 40))
        for p in pts:
            d = project_cv(p, *a, distance, eye_dist, args.res, args.focal_scale) - \
                project_blender(p, *a, pivot, cam, eye_dist, args.res)
            worst = max(worst, float(np.abs(d).max()))
    if worst > 0.05:
        raise SystemExit(f"Camera/angle check FAILED: Blender and estimate_pose disagree by {worst:.3f} px")

    # Direction check on one frame per axis, in plain words.
    c = project_blender((0, 0, 0), 0, 0, 0, pivot, cam, eye_dist, args.res)
    nose_dir = project_blender((0, 0, -1), 30, 0, 0, pivot, cam, eye_dist, args.res) - c
    up_dir = project_blender((0, 0, -1), 0, 30, 0, pivot, cam, eye_dist, args.res) - c
    right = project_blender((1, 0, 0), 0, 0, 30, pivot, cam, eye_dist, args.res) - c
    checks = [("yaw +30 moves the face toward image right", nose_dir[0] > 1),
              ("pitch +30 tips the face up", up_dir[1] < -1),
              ("roll +30 turns the head clockwise (image-right eye goes down)", right[1] > 1)]
    for text, ok in checks:
        print(f"  [{'ok' if ok else 'FAIL'}] {text}")
    if not all(ok for _, ok in checks):
        raise SystemExit("Angle convention check failed")
    print(f"Camera matches estimate_pose (max difference {worst:.4f} px over 300 test projections)")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def grid(args) -> list[tuple[float, float, float]]:
    def steps(mx, st):
        n = int(round(mx / st))
        return [round(i * st, 3) for i in range(-n, n + 1)]
    yaws, pitches = steps(args.yaw_max, args.yaw_step), steps(args.pitch_max, args.pitch_step)
    frames = [(y, p, 0.0) for p in pitches for y in yaws]
    rng = random.Random(args.seed)
    for _ in range(args.roll_frames):
        roll = rng.uniform(5, args.roll_max) * rng.choice((-1, 1))
        frames.append((rng.choice(yaws), rng.choice(pitches), round(roll, 1)))
    return frames


def render(path: Path, roots, rest, pivot, yaw, pitch, roll) -> None:
    m = world_transform(yaw, pitch, roll, pivot)
    for obj in roots:
        obj.matrix_world = m @ rest[obj.name]
    scene = bpy.context.scene
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)


def main() -> None:
    args = parse_args()
    if args.placeholder:
        clear_scene()
        build_placeholder()
        name = args.name or "placeholder"
    elif args.model:
        clear_scene()
        import_model(args.model)
        name = args.name or args.model.stem
    else:
        if not bpy.data.filepath:
            raise SystemExit("Give --model, --placeholder, or open a .blend that contains the model.")
        name = args.name or Path(bpy.data.filepath).stem
    out = args.out or PROJECT / "data" / "renders" / name
    out.mkdir(parents=True, exist_ok=True)

    for obj in list(bpy.context.scene.objects):  # cameras/lights from the file would interfere
        if obj.type in ("CAMERA", "LIGHT"):
            bpy.data.objects.remove(obj, do_unlink=True)
    patterns = [p.strip().lower() for p in args.hide.split(",") if p.strip()]
    for obj in mesh_objects():
        if any(p in obj.name.lower() for p in patterns):
            obj.hide_render = True
            print(f"Hiding {obj.name}")
    meshes = [o for o in mesh_objects() if not o.hide_render]
    if not meshes:
        raise SystemExit("No visible meshes to render.")

    if args.placeholder:
        ox, oy, oz, s = bpy.context.scene["placeholder_frame"]
        pivot, eye_dist, face_rot = Vector((ox, oy, oz)), s, 0.0
    else:
        pivot, eye_dist, face_rot = model_frame(args)

    roots = [o for o in bpy.context.scene.objects if o.parent is None]
    if face_rot:
        turn = Matrix.Translation(pivot) @ Matrix.Rotation(face_rot, 4, "Z") @ Matrix.Translation(-pivot)
        for obj in roots:
            obj.matrix_world = turn @ obj.matrix_world
    bpy.context.view_layer.update()
    rest = {o.name: o.matrix_world.copy() for o in roots}

    apply_look(meshes, args, eye_dist)
    cam, distance = setup_render(args, pivot, eye_dist)
    roots = [o for o in roots if o.name in rest]
    check_convention(cam, pivot, distance, eye_dist, args)

    check_dir = out / "check"
    check_dir.mkdir(exist_ok=True)
    for label, ang in (("frontal", (0, 0, 0)), ("yaw+30", (30, 0, 0)),
                       ("pitch+30", (0, 30, 0)), ("roll+30", (0, 0, 30))):
        render(check_dir / f"{label}.png", roots, rest, pivot, *ang)
    print(f"Axis-check frames -> {check_dir}  (yaw+30 should face image right, pitch+30 look up, "
          f"roll+30 tilt clockwise)")
    if args.check_only:
        return

    frames = grid(args)
    for stale in ("landmarks.npz", "eval.csv"):  # eval_renders caches; invalid after a re-render
        (out / stale).unlink(missing_ok=True)
    with open(out / "labels.csv", "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["file", "yaw", "pitch", "roll"])
        for i, (yaw, pitch, roll) in enumerate(frames):
            fname = f"{i:04d}_y{yaw:+04.0f}_p{pitch:+03.0f}_r{roll:+03.0f}.png"
            render(out / fname, roots, rest, pivot, yaw, pitch, roll)
            writer.writerow([fname, yaw, pitch, roll])
            fh.flush()
            print(f"[{i + 1}/{len(frames)}] {fname}", flush=True)
    print(f"{len(frames)} frames + labels.csv -> {out}")


if __name__ == "__main__":
    main()
