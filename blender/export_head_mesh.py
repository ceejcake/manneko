"""Convert the sculpted anime head (ZBrush OBJ) into web/models/anime_head.bin for the 3D views.

Run inside Blender:
  tools/blender-5.2.5-windows-x64/blender.exe -b --factory-startup -P blender/export_head_mesh.py -- <headMesh.obj> web/models/anime_head.bin

Steps: decimate (~630k -> ~50k triangles), cut off the shoulders below the neck, then move the
mesh into head coordinates (head.js / estimate_pose.py: x = image right, y = down, z = away,
eye distance = 1) so its eyes sit on data/template_fitted.json's eyes (center (0, 0.01, 0.19)).

Measured on the source (Blender Z-up, face toward -Y): eye centers x = +-0.39, z = -0.20; eye
surface at y = -0.76; chin bottom z = -1.32; shoulders begin around z = -1.65.

File layout (little endian): uint32 vertex count, uint32 index count,
float32 xyz * vertices, uint16|uint32 indices (uint16 when vertex count < 65536).
"""
import struct
import sys

import bmesh
import bpy
from mathutils import Vector

argv = sys.argv[sys.argv.index("--") + 1:]
src, dst = argv[0], argv[1]
ratio = float(argv[2]) if len(argv) > 2 else 0.08

EYE_SPACING = 0.78          # Blender units between eye centers
EYE_Z, EYE_Y = -0.20, -0.76  # eye center height and surface depth
NECK_CUT_Z = -1.6
TARGET_EYES = (0.0, 0.01, 0.19)

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.wm.obj_import(filepath=src)
ob = bpy.context.selected_objects[0]
bpy.context.view_layer.objects.active = ob
# The importer stores the Y-up -> Z-up swap as an object rotation; bake it into the vertices.
bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
mod =ob.modifiers.new("dec", "DECIMATE")
mod.ratio = ratio
bpy.ops.object.modifier_apply(modifier=mod.name)

bm = bmesh.new()
bm.from_mesh(ob.data)
geom = bm.verts[:] + bm.edges[:] + bm.faces[:]
cut = bmesh.ops.bisect_plane(bm, geom=geom, plane_co=(0, 0, NECK_CUT_Z), plane_no=(0, 0, 1), clear_inner=True)
# Cap the neck so the cut does not show the inside of the shell.
edges = [e for e in cut["geom_cut"] if isinstance(e, bmesh.types.BMEdge)]
if edges:
    bmesh.ops.holes_fill(bm, edges=edges, sides=0)
bmesh.ops.triangulate(bm, faces=bm.faces[:])
bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-6)
bm.verts.index_update()

s = EYE_SPACING
tx, ty, tz = TARGET_EYES
def to_head(co: Vector):
    return (co.x / s + tx, -(co.z - EYE_Z) / s + ty, (co.y - EYE_Y) / s + tz)

verts = [to_head(v.co) for v in bm.verts]
# Faces wind counter-clockwise seen from outside in Blender's right-handed frame; head
# coordinates flip y and z (still right-handed), so the winding stays valid.
tris = [[v.index for v in f.verts] for f in bm.faces]
idx = [i for t in tris for i in t]

with open(dst, "wb") as fh:
    fh.write(struct.pack("<II", len(verts), len(idx)))
    fh.write(struct.pack(f"<{len(verts) * 3}f", *[c for v in verts for c in v]))
    fh.write(struct.pack(f"<{len(idx)}{'H' if len(verts) < 65536 else 'I'}", *idx))

ys = [v[1] for v in verts]
print(f"wrote {dst}: {len(verts)} verts, {len(tris)} tris, head y {min(ys):.2f}..{max(ys):.2f}")
