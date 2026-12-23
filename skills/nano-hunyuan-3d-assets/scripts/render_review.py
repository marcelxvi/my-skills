"""Quick Cycles diagnostic renderer (front, side_left, back, hero) for raw & textured GLBs."""
from __future__ import annotations

from pathlib import Path
import sys
import bpy
from mathutils import Vector

def render_glb(glb_path: Path, out_dir: Path):
    if not glb_path.is_file():
        raise FileNotFoundError(glb_path)
    prefix = glb_path.stem
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(glb_path))
    objs = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    bpy.ops.object.select_all(action="DESELECT")
    for o in objs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = objs[0]
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    pts = [o.matrix_world @ v.co for o in objs for v in o.data.vertices]
    min_x, max_x = min(p.x for p in pts), max(p.x for p in pts)
    min_y, max_y = min(p.y for p in pts), max(p.y for p in pts)
    min_z, max_z = min(p.z for p in pts), max(p.z for p in pts)
    cx = (min_x + max_x) * 0.5
    cy = (min_y + max_y) * 0.5
    h = max(1e-5, max_z - min_z)
    scale = 0.85 / max(h, max_x-min_x, max_y-min_y)
    for o in objs:
        for v in o.data.vertices:
            v.co = Vector(((v.co.x - cx) * scale, (v.co.y - cy) * scale, (v.co.z - min_z) * scale))
        o.data.update()
        # Give untextured raw meshes a matte warm clay material for crisp silhouette inspection
        if not o.data.materials:
            mat = bpy.data.materials.new("DiagClay")
            mat.use_nodes = True
            bsdf = mat.node_tree.nodes.get("Principled BSDF")
            if bsdf:
                bsdf.inputs["Base Color"].default_value = (0.62, 0.50, 0.39, 1.0)
                bsdf.inputs["Roughness"].default_value = 0.88
            o.data.materials.append(mat)

    print(
        f"[diag] {prefix}: objs={len(objs)} tris={sum(max(0, len(p.vertices)-2) for o in objs for p in o.data.polygons)} "
        f"raw_bbox=({min_x:.3f}..{max_x:.3f}, {min_y:.3f}..{max_y:.3f}, {min_z:.3f}..{max_z:.3f})"
    )

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 16
    scene.cycles.use_denoising = True
    scene.render.resolution_x = 320
    scene.render.resolution_y = 320
    scene.world = bpy.data.worlds.new("DiagWorld")
    scene.world.use_nodes = True
    bg = scene.world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.86, 0.88, 0.91, 1.0)
        bg.inputs["Strength"].default_value = 0.85

    # Soft 3-point lights
    for name, loc, energy in (
        ("Key", (1.6, -1.8, 1.8), 110.0),
        ("Fill", (-1.8, -1.2, 1.2), 60.0),
        ("Back", (-0.6, 2.2, 1.4), 75.0),
    ):
        ld = bpy.data.lights.new(name, type="AREA")
        ld.energy = energy
        ld.size = 1.6
        lo = bpy.data.objects.new(name, ld)
        lo.location = loc
        direction = Vector((0.0, 0.0, 0.42)) - lo.location
        lo.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        scene.collection.objects.link(lo)

    cam_d = bpy.data.cameras.new("Cam")
    cam_d.type = 'ORTHO'
    cam_d.ortho_scale = 1.04
    cam = bpy.data.objects.new("Cam", cam_d)
    scene.collection.objects.link(cam)
    scene.camera = cam

    views = {
        "front": (0.0, -2.05, 0.42),
        "side_left": (2.05, 0.0, 0.42),
        "back": (0.0, 2.05, 0.42),
        "hero": (-0.95, -1.75, 0.72),
    }
    target = Vector((0.0, 0.0, 0.42))
    for vname, loc in views.items():
        cam.location = loc
        cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
        out_path = str(out_dir / f"{prefix}_{vname}.png")
        scene.render.filepath = out_path
        bpy.ops.render.render(write_still=True)
        print(f"[diag] wrote {out_path}")



if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1:]
    if len(args) < 2:
        raise SystemExit("Pass output folder and one or more GLB paths after --.")
    output = Path(args[0]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    for path in args[1:]:
        render_glb(Path(path).resolve(), output)
