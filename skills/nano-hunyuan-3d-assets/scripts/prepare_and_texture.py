"""Reusable headless Blender 5.3 cleanup, UV, concept-projection PBR texturing, baking, Cycles QA & export helper.

Designed for the global `nano-hunyuan-3d-assets` Antigravity skill.
Works on raw Hunyuan3D-2 `.glb` meshes AND multi-material Sculta `.glb` exports.

Example:
  "C:\\Program Files\\Blender Foundation\\Blender 5.3\\blender.exe" --background ^
    --python "<skill>/scripts/prepare_and_texture.py" -- ^
    --input "path\\to\\raw.glb" ^
    --concept-image "path\\to\\cutout.rgba.png" ^
    --height 1.80 --decimate-ratio 0.35 --tex-size 2048 --preset auto ^
    --out-dir "path\\to\\out" --name "SM_Asset" --export-fbx --export-glb
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import bpy
from mathutils import Euler, Vector


PRESETS = {
    # name: (metallic, roughness, bump_strength, noise_scale, sheen)
    "auto":       (0.15, 0.52, 0.12, 45.0, 0.10),
    "dark_metal": (0.90, 0.30, 0.10, 75.0, 0.00),
    "stone":      (0.00, 0.78, 0.28, 35.0, 0.00),
    "wood":       (0.00, 0.68, 0.22, 60.0, 0.00),
    "cloth":      (0.04, 0.62, 0.10, 120.0, 0.45),
    "leather":    (0.06, 0.38, 0.18, 95.0, 0.05),
    "crystal":    (0.05, 0.08, 0.04, 40.0, 0.00),
}


def parse_args() -> argparse.Namespace:
    argv = sys.argv
    argv = argv[argv.index("--") + 1 :] if "--" in argv else []
    p = argparse.ArgumentParser(description="Clean, texture, bake, render & export 3D asset in Blender 5.3")
    p.add_argument("--input", required=True, help="Input .glb/.gltf/.obj/.fbx path")
    p.add_argument("--out-dir", required=True, help="Output directory for .blend, textures, renders, FBX/GLB")
    p.add_argument("--name", default="SM_GeneratedAsset", help="Base asset name")
    p.add_argument("--concept-image", default="", help="Optional front concept image (PNG/JPG) to project & bake as albedo")
    p.add_argument("--back-image", default="", help="Optional back concept image to blend onto rear-facing surfaces")
    p.add_argument("--height", type=float, default=1.80, help="Target world height in meters (<=0 keeps original)")
    p.add_argument("--decimate-ratio", type=float, default=1.0, help="Collapse decimate ratio (0.1-1.0)")
    p.add_argument("--tex-size", type=int, default=2048, help="Baked PBR texture resolution (1024/2048/4096)")
    p.add_argument("--preset", choices=list(PRESETS.keys()), default="auto", help="Material PBR response preset")
    p.add_argument("--keep-uvs", action="store_true", help="Keep existing UVMap instead of Smart UV Project")
    p.add_argument("--keep-materials", action="store_true", help="Preserve multi-material slots (best for Sculta GLBs)")
    p.add_argument("--yaw-deg", type=float, default=0.0, help="Optional Z rotation applied before projection/export")
    p.add_argument("--samples", type=int, default=32, help="Cycles QA render samples")
    p.add_argument("--bake-samples", type=int, default=8, help="Cycles bake samples")
    p.add_argument("--export-fbx", action="store_true", help="Export UE5-friendly FBX")
    p.add_argument("--export-glb", action="store_true", help="Export GLB with packed textures")
    p.add_argument("--no-render", action="store_true", help="Skip 4-view Cycles QA renders")
    return p.parse_args(argv)


def clear_and_configure(samples: int):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = False
    vts = [i.identifier for i in scene.view_settings.bl_rna.properties["view_transform"].enum_items]
    scene.view_settings.view_transform = "AgX" if "AgX" in vts else "Filmic"
    scene.render.image_settings.file_format = "PNG"


def import_asset(path: Path):
    ext = path.suffix.lower()
    if ext in {".glb", ".gltf"}:
        bpy.ops.import_scene.gltf(filepath=str(path))
    elif ext == ".fbx":
        bpy.ops.import_scene.fbx(filepath=str(path))
    elif ext == ".obj":
        bpy.ops.wm.obj_import(filepath=str(path))
    else:
        raise ValueError(f"Unsupported input format: {ext}")


def deduplicate_materials(meshes: list[bpy.types.Object]):
    canonical: dict[str, bpy.types.Material] = {}
    for mat in list(bpy.data.materials):
        base = mat.name.split(".")[0]
        if base not in canonical:
            mat.name = base
            canonical[base] = mat
    for obj in meshes:
        for slot in obj.material_slots:
            if slot.material:
                base = slot.material.name.split(".")[0]
                if base in canonical:
                    slot.material = canonical[base]
    for mat in list(bpy.data.materials):
        if mat.users == 0:
            bpy.data.materials.remove(mat)


def normalize_transform(meshes: list[bpy.types.Object], height: float, yaw_deg: float) -> tuple[Vector, Vector]:
    bpy.ops.object.select_all(action="DESELECT")
    for o in meshes:
        o.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    bpy.ops.object.make_single_user(object=False, obdata=True, material=False)
    if abs(yaw_deg) > 1e-4:
        for o in meshes:
            o.rotation_euler.z += math.radians(yaw_deg)
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)

    bpy.context.view_layer.update()
    pts = [o.matrix_world @ Vector(c) for o in meshes for c in o.bound_box]
    lo = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    hi = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    cx, cy = (lo.x + hi.x) * 0.5, (lo.y + hi.y) * 0.5
    raw_h = max(1e-5, hi.z - lo.z)
    scale = (height / raw_h) if height > 0 else 1.0

    for o in meshes:
        o.location = (o.location - Vector((cx, cy, lo.z))) * scale
        o.scale *= scale
    bpy.ops.object.transform_apply(location=True, rotation=False, scale=True)

    bpy.context.view_layer.update()
    pts2 = [o.matrix_world @ Vector(c) for o in meshes for c in o.bound_box]
    lo2 = Vector((min(p.x for p in pts2), min(p.y for p in pts2), min(p.z for p in pts2)))
    hi2 = Vector((max(p.x for p in pts2), max(p.y for p in pts2), max(p.z for p in pts2)))
    print(f"Normalized bounds: {tuple(round(x, 3) for x in lo2)} .. {tuple(round(x, 3) for x in hi2)} (scale={scale:.4f})")
    return lo2, hi2


def decimate_and_unwrap(meshes: list[bpy.types.Object], ratio: float, keep_uvs: bool):
    for o in meshes:
        bpy.ops.object.select_all(action="DESELECT")
        o.select_set(True)
        bpy.context.view_layer.objects.active = o
        if 0.0 < ratio < 0.999:
            mod = o.modifiers.new("Decimate", "DECIMATE")
            mod.ratio = ratio
            bpy.ops.object.modifier_apply(modifier=mod.name)
        for p in o.data.polygons:
            p.use_smooth = True
        if not o.data.uv_layers:
            o.data.uv_layers.new(name="UVMap")

    # Multi-object Edit Mode unwrap packs all meshes cleanly into one shared non-overlapping UV atlas!
    if not keep_uvs:
        bpy.ops.object.select_all(action="DESELECT")
        for o in meshes:
            o.select_set(True)
        bpy.context.view_layer.objects.active = meshes[0]
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(angle_limit=math.radians(66), island_margin=0.008)
        bpy.ops.object.mode_set(mode="OBJECT")

    total_f = sum(len(o.data.polygons) for o in meshes)
    print(f"Mesh count={len(meshes)} | total faces={total_f}")


def add_procedural_pbr_to_mat(mat: bpy.types.Material, preset: str):
    metal_d, rough_d, bump_s, n_scale, sheen_d = PRESETS[preset]
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if not bsdf:
        return
    if not bsdf.inputs["Metallic"].is_linked and bsdf.inputs["Metallic"].default_value < 0.05:
        bsdf.inputs["Metallic"].default_value = metal_d
    if "Sheen Weight" in bsdf.inputs and not bsdf.inputs["Sheen Weight"].is_linked:
        bsdf.inputs["Sheen Weight"].default_value = max(bsdf.inputs["Sheen Weight"].default_value, sheen_d)

    if not bsdf.inputs["Normal"].is_linked and bump_s > 0:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        ns = nt.nodes.new("ShaderNodeTexNoise")
        ns.inputs["Scale"].default_value = n_scale
        ns.inputs["Detail"].default_value = 8.0
        ns.inputs["Roughness"].default_value = 0.60
        nt.links.new(tc.outputs["Object"], ns.inputs["Vector"])

        if not bsdf.inputs["Roughness"].is_linked:
            base_r = bsdf.inputs["Roughness"].default_value if bsdf.inputs["Roughness"].default_value > 0.02 else rough_d
            mr = nt.nodes.new("ShaderNodeMapRange")
            mr.inputs["To Min"].default_value = max(0.05, base_r - 0.10)
            mr.inputs["To Max"].default_value = min(0.95, base_r + 0.10)
            nt.links.new(ns.outputs["Fac"], mr.inputs["Value"])
            nt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])

        bp = nt.nodes.new("ShaderNodeBump")
        bp.inputs["Strength"].default_value = bump_s
        bp.inputs["Distance"].default_value = 0.003
        nt.links.new(ns.outputs["Fac"], bp.inputs["Height"])
        nt.links.new(bp.outputs["Normal"], bsdf.inputs["Normal"])


def project_and_bake_concept(
    meshes: list[bpy.types.Object],
    lo: Vector,
    hi: Vector,
    front_img_path: Path,
    back_img_path: Path | None,
    tex_size: int,
    preset: str,
    bake_samples: int,
    out_dir: Path,
    asset_name: str,
):
    """Project concept art planarly from -Y (and optional +Y back view), then bake real UV BaseColor/Roughness/Normal PNGs."""
    # Join copies only for projection? Easier: create temporary projection shader directly on each mesh, then bake into shared atlas.
    sx = max(1e-4, hi.x - lo.x)
    sz = max(1e-4, hi.z - lo.z)
    metal_d, rough_d, bump_s, n_scale, sheen_d = PRESETS[preset]

    # Auto-crop transparent (alpha) margins so the projected subject fills [0..1] cleanly!
    front_img = bpy.data.images.load(str(front_img_path), check_existing=True)
    back_img = bpy.data.images.load(str(back_img_path), check_existing=True) if back_img_path else front_img

    def crop_bounds(img: bpy.types.Image) -> tuple[float, float, float, float]:
        w, h = img.size[0], img.size[1]
        if w <= 0 or h <= 0:
            return (0.0, 0.0, 1.0, 1.0)
        px = img.pixels[:]
        # Sample alpha if image has transparency; otherwise detect non-uniform border color
        has_alpha = any(px[i] < 0.95 for i in range(3, len(px), 16))
        if has_alpha:
            xs = [((i // 4) % w) for i in range(0, len(px), 4) if px[i + 3] > 0.25]
            ys = [((i // 4) // w) for i in range(0, len(px), 4) if px[i + 3] > 0.25]
        else:
            br, bg_c, bb = px[0], px[1], px[2]
            xs = []
            ys = []
            for y in range(0, h, 4):
                for x in range(0, w, 4):
                    idx = (y * w + x) * 4
                    if abs(px[idx] - br) + abs(px[idx + 1] - bg_c) + abs(px[idx + 2] - bb) > 0.12:
                        xs.append(x)
                        ys.append(y)
        if not xs or not ys:
            return (0.0, 0.0, 1.0, 1.0)
        return (min(xs) / w, min(ys) / h, max(xs) / w, max(ys) / h)

    fx0, fy0, fx1, fy1 = crop_bounds(front_img)
    bx0, by0, bx1, by1 = crop_bounds(back_img)
    print(f"Auto-crop front=({fx0:.2f},{fy0:.2f})..({fx1:.2f},{fy1:.2f}) back=({bx0:.2f},{by0:.2f})..({bx1:.2f},{by1:.2f})")

    # Build temporary projection shader mapping world (X,Z) into the cropped subject bounds [u0..u1, v0..v1]
    proj_mat = bpy.data.materials.new(name=f"M_{asset_name}_Proj")
    nt = proj_mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geom.outputs["Position"], sep.inputs["Vector"])

    def build_mapped_tex(img: bpy.types.Image, b: tuple[float, float, float, float]):
        mx = nt.nodes.new("ShaderNodeMapRange")
        mx.inputs["From Min"].default_value = lo.x
        mx.inputs["From Max"].default_value = hi.x
        mx.inputs["To Min"].default_value = b[0]
        mx.inputs["To Max"].default_value = b[2]
        mx.clamp = True
        nt.links.new(sep.outputs["X"], mx.inputs["Value"])

        mz = nt.nodes.new("ShaderNodeMapRange")
        mz.inputs["From Min"].default_value = lo.z
        mz.inputs["From Max"].default_value = hi.z
        mz.inputs["To Min"].default_value = b[1]
        mz.inputs["To Max"].default_value = b[3]
        mz.clamp = True
        nt.links.new(sep.outputs["Z"], mz.inputs["Value"])

        cb = nt.nodes.new("ShaderNodeCombineXYZ")
        nt.links.new(mx.outputs["Result"], cb.inputs["X"])
        nt.links.new(mz.outputs["Result"], cb.inputs["Y"])

        tn = nt.nodes.new("ShaderNodeTexImage")
        tn.image = img
        tn.extension = "EXTEND"
        nt.links.new(cb.outputs["Vector"], tn.inputs["Vector"])
        return tn

    tex_f = build_mapped_tex(front_img, (fx0, fy0, fx1, fy1))
    tex_b = build_mapped_tex(back_img, (bx0, by0, bx1, by1))

    # Front faces (-Y normal) sample front_img; back faces (+Y normal) sample back_img
    nsep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geom.outputs["Normal"], nsep.inputs["Vector"])
    ramp = nt.nodes.new("ShaderNodeMapRange")
    ramp.inputs["From Min"].default_value = -0.15
    ramp.inputs["From Max"].default_value = 0.15
    ramp.clamp = True
    nt.links.new(nsep.outputs["Y"], ramp.inputs["Value"])

    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    nt.links.new(ramp.outputs["Result"], mix.inputs["Factor"])
    nt.links.new(tex_f.outputs["Color"], mix.inputs[6])
    nt.links.new(tex_b.outputs["Color"], mix.inputs[7])
    nt.links.new(mix.outputs[2], bsdf.inputs["Base Color"])

    bsdf.inputs["Metallic"].default_value = metal_d
    bsdf.inputs["Roughness"].default_value = rough_d
    if "Sheen Weight" in bsdf.inputs:
        bsdf.inputs["Sheen Weight"].default_value = sheen_d

    # Micro-detail procedural noise for Roughness & Normal baking
    tc = nt.nodes.new("ShaderNodeTexCoord")
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = n_scale
    noise.inputs["Detail"].default_value = 8.0
    nt.links.new(tc.outputs["Object"], noise.inputs["Vector"])

    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["To Min"].default_value = max(0.05, rough_d - 0.12)
    mr.inputs["To Max"].default_value = min(0.95, rough_d + 0.12)
    nt.links.new(noise.outputs["Fac"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], bsdf.inputs["Roughness"])

    bp = nt.nodes.new("ShaderNodeBump")
    bp.inputs["Strength"].default_value = bump_s
    bp.inputs["Distance"].default_value = 0.003
    nt.links.new(noise.outputs["Fac"], bp.inputs["Height"])
    nt.links.new(bp.outputs["Normal"], bsdf.inputs["Normal"])

    # Assign projection shader to all meshes
    for o in meshes:
        o.data.materials.clear()
        o.data.materials.append(proj_mat)

    # Bake BaseColor, Roughness, and Normal maps into real PNG files!
    tex_dir = out_dir / "textures"
    tex_dir.mkdir(parents=True, exist_ok=True)
    scene = bpy.context.scene
    scene.cycles.samples = bake_samples
    scene.render.bake.margin = 8
    scene.render.bake.use_clear = False

    def bake_channel(label: str, bake_type: str, colorspace: str, pass_filter: set[str] | None = None) -> Path:
        img = bpy.data.images.new(f"{asset_name}_{label}", width=tex_size, height=tex_size, alpha=False)
        img.colorspace_settings.name = colorspace
        if bake_type == "NORMAL":
            img.pixels = [0.5, 0.5, 1.0, 1.0] * (tex_size * tex_size)
        tgt_node = nt.nodes.new("ShaderNodeTexImage")
        tgt_node.image = img
        for n in nt.nodes:
            n.select = False
        tgt_node.select = True
        nt.nodes.active = tgt_node

        bpy.ops.object.select_all(action="DESELECT")
        for o in meshes:
            o.select_set(True)
        bpy.context.view_layer.objects.active = meshes[0]
        if pass_filter:
            bpy.ops.object.bake(type=bake_type, pass_filter=pass_filter)
        else:
            bpy.ops.object.bake(type=bake_type)

        out_png = tex_dir / f"{asset_name}_{label}.png"
        img.filepath_raw = str(out_png)
        img.file_format = "PNG"
        img.save()
        nt.nodes.remove(tgt_node)
        print(f"Baked {label} -> {out_png} (aspect X={sx:.2f}m Z={sz:.2f}m)")
        return out_png

    # Bake BaseColor via EMIT so Metallic surfaces (e.g., dark_metal=0.90) never bake black!
    emit_node = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(mix.outputs[2], emit_node.inputs["Color"])
    nt.links.new(emit_node.outputs["Emission"], out.inputs["Surface"])
    albedo_png = bake_channel("BaseColor", "EMIT", "sRGB")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    nt.nodes.remove(emit_node)

    rough_png = bake_channel("Roughness", "ROUGHNESS", "Non-Color")
    normal_png = bake_channel("Normal", "NORMAL", "Non-Color")

    # Replace projection shader with clean, portable Principled BSDF wired to the baked PNGs!
    final_mat = bpy.data.materials.new(name=f"M_{asset_name}")
    fnt = final_mat.node_tree
    fnt.nodes.clear()
    fout = fnt.nodes.new("ShaderNodeOutputMaterial")
    fbsdf = fnt.nodes.new("ShaderNodeBsdfPrincipled")
    fnt.links.new(fbsdf.outputs["BSDF"], fout.inputs["Surface"])

    n_alb = fnt.nodes.new("ShaderNodeTexImage")
    n_alb.image = bpy.data.images.load(str(albedo_png))
    n_alb.image.colorspace_settings.name = "sRGB"
    n_alb.image.pack()
    fnt.links.new(n_alb.outputs["Color"], fbsdf.inputs["Base Color"])

    n_rgh = fnt.nodes.new("ShaderNodeTexImage")
    n_rgh.image = bpy.data.images.load(str(rough_png))
    n_rgh.image.colorspace_settings.name = "Non-Color"
    n_rgh.image.pack()
    fnt.links.new(n_rgh.outputs["Color"], fbsdf.inputs["Roughness"])

    n_nrm = fnt.nodes.new("ShaderNodeTexImage")
    n_nrm.image = bpy.data.images.load(str(normal_png))
    n_nrm.image.colorspace_settings.name = "Non-Color"
    n_nrm.image.pack()
    nrm_node = fnt.nodes.new("ShaderNodeNormalMap")
    fnt.links.new(n_nrm.outputs["Color"], nrm_node.inputs["Color"])
    fnt.links.new(nrm_node.outputs["Normal"], fbsdf.inputs["Normal"])

    fbsdf.inputs["Metallic"].default_value = metal_d
    if "Sheen Weight" in fbsdf.inputs:
        fbsdf.inputs["Sheen Weight"].default_value = sheen_d

    for o in meshes:
        o.data.materials.clear()
        o.data.materials.append(final_mat)
    bpy.data.materials.remove(proj_mat)


def setup_studio(center: Vector, span: float):
    scene = bpy.context.scene
    world = bpy.data.worlds.new("QAWorld")
    scene.world = world
    bg = next(n for n in world.node_tree.nodes if n.type == "BACKGROUND")
    bg.inputs["Color"].default_value = (0.025, 0.028, 0.038, 1.0)
    bg.inputs["Strength"].default_value = 0.7

    def add_area(name, offset, energy, color, size):
        ld = bpy.data.lights.new(name, "AREA")
        ld.energy = energy * (span ** 2)
        ld.color = color
        ld.size = size * span
        lo = bpy.data.objects.new(name, ld)
        scene.collection.objects.link(lo)
        lo.location = center + Vector(offset) * span
        lo.rotation_euler = (center - lo.location).to_track_quat("-Z", "Y").to_euler()

    add_area("Key", (1.2, -1.6, 1.0), 110.0, (0.98, 0.96, 0.94), 1.0)
    add_area("Rim", (-1.4, 1.3, 0.8), 140.0, (0.62, 0.78, 1.0), 0.9)
    add_area("Fill", (-1.1, -1.2, 0.3), 45.0, (1.0, 0.90, 0.80), 1.2)


def render_qa_views(lo: Vector, hi: Vector, out_dir: Path, name: str, samples: int):
    scene = bpy.context.scene
    scene.cycles.samples = samples
    center = (lo + hi) * 0.5
    span = max(0.3, (hi - lo).length)
    setup_studio(center, span)
    dist = span * 1.55

    views = [
        ("front",         center + Vector((0.0, -dist, span * 0.08))),
        ("three_quarter", center + Vector((dist * 0.65, -dist * 0.78, span * 0.25))),
        ("back",          center + Vector((dist * 0.15, dist, span * 0.10))),
        ("top",           center + Vector((0.0, -dist * 0.18, dist * 1.02))),
    ]
    rdir = out_dir / "renders"
    rdir.mkdir(parents=True, exist_ok=True)
    for label, loc in views:
        cd = bpy.data.cameras.new("QACam")
        cd.lens = 48.0
        co = bpy.data.objects.new("QACam", cd)
        scene.collection.objects.link(co)
        co.location = loc
        co.rotation_euler = (center - loc).to_track_quat("-Z", "Y").to_euler()
        scene.camera = co
        scene.render.resolution_x = 896
        scene.render.resolution_y = 896
        out_png = rdir / f"{name}_{label}.png"
        scene.render.filepath = str(out_png)
        bpy.ops.render.render(write_still=True)
        bpy.data.objects.remove(co, do_unlink=True)
        bpy.data.cameras.remove(cd, do_unlink=True)
        print(f"Rendered {out_png}")


def main():
    args = parse_args()
    in_path = Path(args.input).resolve()
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    clear_and_configure(args.samples)
    import_asset(in_path)
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not meshes:
        raise RuntimeError(f"No mesh objects found in {in_path}")

    deduplicate_materials(meshes)
    lo, hi = normalize_transform(meshes, args.height, args.yaw_deg)
    decimate_and_unwrap(meshes, args.decimate_ratio, args.keep_uvs)

    if args.concept_image and not args.keep_materials:
        back = Path(args.back_image).resolve() if args.back_image else None
        project_and_bake_concept(
            meshes, lo, hi,
            Path(args.concept_image).resolve(), back,
            args.tex_size, args.preset, args.bake_samples,
            out_dir, args.name,
        )
    else:
        for mat in list(bpy.data.materials):
            if mat.users > 0:
                add_procedural_pbr_to_mat(mat, args.preset)

    blend_path = out_dir / f"{args.name}.blend"
    bpy.ops.wm.save_as_mainfile(filepath=str(blend_path))
    print(f"Saved {blend_path}")

    if not args.no_render:
        render_qa_views(lo, hi, out_dir, args.name, args.samples)

    bpy.ops.object.select_all(action="DESELECT")
    for o in bpy.context.scene.objects:
        if o.type in {"MESH", "EMPTY"}:
            o.select_set(True)

    if args.export_fbx:
        fbx_path = out_dir / f"{args.name}.fbx"
        bpy.ops.export_scene.fbx(
            filepath=str(fbx_path),
            use_selection=True,
            axis_forward="X",
            axis_up="Z",
            apply_unit_scale=True,
            apply_scale_options="FBX_SCALE_ALL",
            mesh_smooth_type="FACE",
            use_mesh_modifiers=True,
            path_mode="COPY",
            embed_textures=True,
        )
        print(f"Exported FBX -> {fbx_path}")

    if args.export_glb:
        glb_path = out_dir / f"{args.name}.glb"
        bpy.ops.export_scene.gltf(
            filepath=str(glb_path),
            use_selection=True,
            export_format="GLB",
        )
        print(f"Exported GLB -> {glb_path}")


if __name__ == "__main__":
    main()
