"""Shared Blender assembly and bake. Start from the adjacent species_profile.py."""
from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path

import bpy
import bmesh
from mathutils import Vector

REPO_ROOT = str(Path.cwd())
PIPELINE_DIR = str(Path(__file__).resolve().parents[1])
if PIPELINE_DIR not in sys.path:
    sys.path.insert(0, PIPELINE_DIR)

import align_canonical as ac
import export_validate as exp
import modular_plush as mp
import rig as pet_rig

SPECIES = {
    "id": "REPLACE_SPECIES_ID",
    "has_tail": True,
    "raw_glb": os.path.join(REPO_ROOT, "target", "REPLACE_SPECIES_ID", "raw", "hero_raw.glb"),
    "inputs_dir": os.path.join(REPO_ROOT, "target", "REPLACE_SPECIES_ID", "inputs"),
    "out_dir": os.path.join(REPO_ROOT, "target", "REPLACE_SPECIES_ID", "bake"),
    "out_glb": os.path.join(REPO_ROOT, "target", "REPLACE_SPECIES_ID", "model.glb"),
    "spec_path": os.path.join(REPO_ROOT, "assets", "pals", "REPLACE_SPECIES_ID", "spec.json"),
    "target_height": 0.828,
    "target_cy": 0.012,
    "fur_sample_xy": (440, 580, 320, 420),     # top-down back_bled patch
    "cream_sample_xy": (440, 480, 708, 732),   # top-down front_bled belly patch
    "prop_back_linear_rgba": (0.70, 0.60, 0.45, 1.0),
    "has_whiskers": True,
}


def build_signature_prop() -> tuple:
    """Replace with species-specific standalone watertight prop (top Z <= 0.303!)."""
    raise NotImplementedError("Implement build_signature_prop() for this species (top Z <= 0.303)")


def configure(species, seed, *, project=None, work_dir=None, spec_path=None, frame_path=None, **settings):
    """Set up the same repository-relative paths for every species profile."""
    root = Path(project or REPO_ROOT).resolve()
    work = Path(work_dir or root / "target/species_v10" / species).resolve()
    SPECIES.update(
        id=species, raw_glb=str(work / "raw" / f"{species}-{seed}.glb"),
        inputs_dir=str(work / "inputs"), out_dir=str(work / "bake"),
        out_glb=str(work / "model.glb"),
        spec_path=str(Path(spec_path or root / "assets/pals" / species / "spec.json").resolve()),
        frame_path=str(Path(frame_path or root / "assets/pals/canonical_frame.json").resolve()),
    )
    SPECIES.update(settings)


def validate_modular_parts(parts):
    for obj in parts:
        mesh = bmesh.new()
        try:
            mesh.from_mesh(obj.data)
            defects = sum(not edge.is_manifold or not edge.is_contiguous for edge in mesh.edges)
            volume = mesh.calc_volume(signed=True)
            print(f"[part-check] {obj.name} volume={volume:.6f}, edge defects={defects}")
            if defects or volume <= 0:
                raise ValueError(f"{obj.name} needs a closed mesh with outward normals before baking.")
            if obj.name == "body":
                before = len(mesh.verts)
                mp._keep_largest_component(mesh)
                if len(mesh.verts) != before:
                    raise ValueError("Body must be one connected head, neck, torso and feet mesh.")
            if obj.name == "signature_prop" and max((obj.matrix_world @ v.co).z for v in mesh.verts) > 0.305:
                raise ValueError("Signature prop reaches into the collar clearance.")
        finally:
            mesh.free()


def main(profile=None):
    with open(SPECIES["spec_path"], "r", encoding="utf-8") as f:
        spec = json.load(f)
    with open(SPECIES["frame_path"], "r", encoding="utf-8") as f:
        frame_spec = json.load(f)
    with open(os.path.join(SPECIES["inputs_dir"], "input_bounds.json"), "r", encoding="utf-8") as f:
        bounds_px = json.load(f)
    if "back_body_y" in SPECIES:
        bounds_px["back"]["proj_ay"] = SPECIES["back_body_y"]

    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=SPECIES["raw_glb"])
    hi_raw = [o for o in bpy.context.scene.objects if o.type == "MESH"][0]
    hi_raw.name = "hero_raw"
    bpy.context.view_layer.objects.active = hi_raw
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.remove_doubles(threshold=0.000001)
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.object.mode_set(mode="OBJECT")

    # 1. Canonical alignment (head/torso centerline, NOT overall bbox!)
    ac.align_objects_to_canonical_center([hi_raw], target_height=SPECIES["target_height"], target_cy=SPECIES["target_cy"], primary_obj=hi_raw)
    if profile and hasattr(profile, "align"):
        profile.align(hi_raw)
    if SPECIES["has_whiskers"]:
        mp.smooth_cheek_whisker_grooves(hi_raw)

    pts = [v.co for v in hi_raw.data.vertices]
    head_pts = [p for p in pts if p.z >= 0.40]
    proj_bbox = (
        min(p.x for p in head_pts), max(p.x for p in head_pts),
        min(p.y for p in head_pts), max(p.y for p in head_pts),
        min(p.z for p in pts), max(p.z for p in pts),
    )

    # 2. Continuous body (NEVER bisect the neck!) + modular arms/prop/optional tail
    body, hi_body = mp.extract_continuous_body(hi_raw, target_tris=SPECIES.get("body_tris", 12400),
                                              has_tail=SPECIES["has_tail"], **SPECIES.get("body_options", {}))
    arm_l, arm_r, hi_arm_l, hi_arm_r = mp.build_swept_arm_pair(**SPECIES.get("arms", {}))
    prop, hi_prop = profile.build_signature_prop() if profile else build_signature_prop()
    textured_parts = [body, arm_l, arm_r, prop]
    hi_parts = [hi_body, hi_arm_l, hi_arm_r, hi_prop]

    tail = None
    if SPECIES["has_tail"]:
        tail, hi_tail = (profile.tail(hi_raw) if profile and hasattr(profile, "tail")
                         else mp.extract_center_back_tail(hi_raw, target_tris=1800))
        textured_parts.append(tail)
        hi_parts.append(hi_tail)
    bpy.data.objects.remove(hi_raw, do_unlink=True)
    if profile and hasattr(profile, "finish_parts"):
        profile.finish_parts(textured_parts, hi_parts)
    validate_modular_parts(textured_parts)

    # 3. Shared 1024x1024 Smart UV atlas + Cycles PBR bake
    bpy.ops.object.select_all(action="DESELECT")
    for obj in textured_parts:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = body
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(72.0), island_margin=0.015, scale_to_bounds=True)
    bpy.ops.object.mode_set(mode="OBJECT")

    front_img = bpy.data.images.load(bounds_px["front"]["bled_path"])
    front_img.colorspace_settings.name = "sRGB"
    side_img = bpy.data.images.load(bounds_px["side_left"]["bled_path"])
    side_img.colorspace_settings.name = "sRGB"
    back_img = bpy.data.images.load(bounds_px["back"]["bled_path"])
    back_img.colorspace_settings.name = "sRGB"

    fx0, fx1, fy0, fy1 = SPECIES["fur_sample_xy"]
    cx0, cx1, cy0, cy1 = SPECIES["cream_sample_xy"]
    palette = (
        mp.sample_image_region_linear(bounds_px["back"]["bled_path"], fx0, fx1, fy0, fy1),
        mp.sample_image_region_linear(bounds_px["front"]["bled_path"], cx0, cx1, cy0, cy1),
        SPECIES["prop_back_linear_rgba"],
    )
    imgs = (front_img, side_img, back_img)
    src_mats = {
        "body": mp.make_3view_source_material("MatSrc_Body", "body", proj_bbox, imgs, palette, bounds_px),
        "arm_l": mp.make_3view_source_material("MatSrc_Arm", "arm", proj_bbox, imgs, palette, bounds_px),
        "arm_r": mp.make_3view_source_material("MatSrc_Arm", "arm", proj_bbox, imgs, palette, bounds_px),
        "signature_prop": mp.make_3view_source_material("MatSrc_Prop", "prop", proj_bbox, imgs, palette, bounds_px),
    }
    if tail is not None:
        src_mats["tail"] = mp.make_3view_source_material("MatSrc_Tail", "tail", proj_bbox, imgs, palette, bounds_px)

    if profile and hasattr(profile, "materials"):
        profile.materials(src_mats, imgs, proj_bbox)
    bake = {"tex_res": 2048, "samples": 32, **SPECIES.get("bake", {})}
    bc_path, norm_path, orm_path, eye_l, eye_r, _nose, el_fy, er_fy, w_uv, l_uv = mp.bake_shared_pbr_atlas(
        textured_parts, hi_parts, src_mats, body, SPECIES["out_dir"], prop_mat_name="MatSrc_Prop", ao_floor=0.56, **bake
    )

    # 4. Whiskers + singularity-free tucked eyelids anchored to raycast true_front_y
    whisker_objs = mp.build_whiskers(body) if SPECIES["has_whiskers"] else []
    for wobj in whisker_objs:
        for loop in wobj.data.uv_layers.new(name="UVMap").data:
            loop.uv = w_uv

    lid_l_pivot = Vector((eye_l.x, el_fy + 0.044, eye_l.z - 0.005))
    lid_r_pivot = Vector((eye_r.x, er_fy + 0.044, eye_r.z - 0.005))
    eyelid_l = mp.build_eyelid_shell("eyelid_l", lid_l_pivot)
    eyelid_r = mp.build_eyelid_shell("eyelid_r", lid_r_pivot)
    for lobj in (eyelid_l, eyelid_r):
        for loop in lobj.data.uv_layers.new(name="UVMap").data:
            loop.uv = l_uv

    all_parts = textured_parts + whisker_objs + [eyelid_l, eyelid_r]

    # 5. Exact measured pivots + universal 16-bone altpet_rig_v1 skinning
    def b2g(vec: Vector):
        return [round(float(vec.x), 4), round(float(vec.z), 4), round(float(-vec.y), 4)]

    ear_l_pts = [v.co for v in body.data.vertices if v.co.x < -0.21 and v.co.z > 0.70]
    ear_r_pts = [v.co for v in body.data.vertices if v.co.x > 0.21 and v.co.z > 0.70]
    ear_l_ctr = sum(ear_l_pts, Vector((0, 0, 0))) / max(1, len(ear_l_pts))
    ear_r_ctr = sum(ear_r_pts, Vector((0, 0, 0))) / max(1, len(ear_r_pts))

    rig_spec = json.loads(json.dumps(spec))
    rig_spec["landmarks"].update({
        "root": [0.0, 0.0, 0.0],
        "pelvis": [0.0, 0.145, 0.0],
        "spine": [0.0, 0.265, 0.0],
        "chest": [0.0, 0.335, 0.0],
        "neck": [0.0, 0.382, -0.008],
        "head": [0.0, 0.545, 0.010],
        "ear_l": b2g(Vector((ear_l_ctr.x + 0.025, ear_l_ctr.y, ear_l_ctr.z - 0.028))),
        "ear_r": b2g(Vector((ear_r_ctr.x - 0.025, ear_r_ctr.y, ear_r_ctr.z - 0.028))),
        "eyelid_l": b2g(lid_l_pivot),
        "eyelid_r": b2g(lid_r_pivot),
        "shoulder_l": [-0.130, 0.315, -0.015],
        "paw_l": [-0.125, 0.244, 0.175],
        "shoulder_r": [0.130, 0.315, -0.015],
        "paw_r": [0.125, 0.244, 0.175],
        "tail_base": [0.0, 0.085, -0.220],
        "lid_pivot_offset": [0.0, 0.0, 0.0],
    })
    if tail is not None:
        tip_v = max(tail.data.vertices, key=lambda v: v.co.x)
        rig_spec["landmarks"]["tail_tip"] = b2g(Vector((tip_v.co.x, tip_v.co.y, max(0.055, tip_v.co.z))))
    rig_spec["landmarks"].update(SPECIES.get("landmark_overrides", {}))

    arm_obj = pet_rig.build_armature(rig_spec, all_parts)
    pet_rig.skin_modular_pet(arm_obj, {
        "body": body,
        "arm_l": arm_l,
        "arm_r": arm_r,
        "signature_prop": prop,
        "tail": tail,
        "eyelid_l": eyelid_l,
        "eyelid_r": eyelid_r,
        "head_rigid": whisker_objs,
    })

    eyelid_vcount = len(eyelid_l.data.vertices) + len(eyelid_r.data.vertices)
    plush_mat = mp.apply_plush_material(f"{SPECIES['id']}_Plush", bc_path, norm_path, orm_path)
    for part in all_parts:
        part.data.materials.clear()
        part.data.materials.append(plush_mat)

    bpy.ops.object.select_all(action="DESELECT")
    for obj in all_parts:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = body
    bpy.ops.object.join()
    body.name = SPECIES["id"]
    bpy.ops.object.vertex_group_limit_total(group_select_mode="ALL", limit=4)
    bpy.ops.object.vertex_group_normalize_all(group_select_mode="ALL", lock_active=False)

    ac.validate_rig_contract(arm_obj, body, eyelid_vcount, max_tris=19500, has_tail=SPECIES["has_tail"])
    envelope = ac.validate_wearable_envelope(body, frame_spec)
    if not all(envelope["checks"].values()):
        raise ValueError(f"Wearable envelope failed: {envelope['checks']}")
    output = Path(SPECIES["out_glb"])
    temporary = output.with_suffix(".partial.glb")
    exp.export_and_validate(arm_obj, body, str(temporary))
    temporary.replace(output)


if __name__ == "__main__":
    main()
