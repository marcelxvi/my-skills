"""Exports rigged Option-C GLB preserving ORM (R=AO, G=Roughness, B=Sheen) and validates."""
from __future__ import annotations

import os
import bpy
from mathutils import Vector

EXPECTED_BONES = [
    "root",
    "pelvis",
    "spine",
    "chest",
    "neck",
    "head",
    "ear_l",
    "ear_r",
    "eyelid_l",
    "eyelid_r",
    "shoulder_l",
    "paw_l",
    "shoulder_r",
    "paw_r",
    "tail_base",
    "tail_tip",
]


def export_and_validate(arm_obj, joined_obj, out_glb_path: str):
    mat = joined_obj.data.materials[0]
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    sep = nt.nodes.get("orm_sep_node")

    # Temporarily wire ORM.B -> Metallic during glTF export so Blender embeds our exact
    # R=AO, G=Roughness, B=Sheen PNG without zeroing the B channel!
    sheen_link_removed = False
    if sep is not None:
        if "Sheen Weight" in bsdf.inputs and bsdf.inputs["Sheen Weight"].is_linked:
            for lk in list(bsdf.inputs["Sheen Weight"].links):
                nt.links.remove(lk)
                sheen_link_removed = True
        nt.links.new(sep.outputs["Blue"], bsdf.inputs["Metallic"])

    bpy.ops.file.pack_all()
    bpy.ops.object.select_all(action="DESELECT")
    arm_obj.select_set(True)
    joined_obj.select_set(True)
    bpy.context.view_layer.objects.active = arm_obj

    bpy.ops.export_scene.gltf(
        filepath=out_glb_path,
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_apply=False,
        export_skins=True,
        export_tangents=True,
        export_normals=True,
        export_texcoords=True,
        export_materials="EXPORT",
    )

    # Restore preview shader wiring (Metallic=0, Sheen=ORM.B)
    if sep is not None:
        for lk in list(bsdf.inputs["Metallic"].links):
            nt.links.remove(lk)
        bsdf.inputs["Metallic"].default_value = 0.0
        if sheen_link_removed and "Sheen Weight" in bsdf.inputs:
            nt.links.new(sep.outputs["Blue"], bsdf.inputs["Sheen Weight"])

    # Validation report
    tris = sum(max(0, len(p.vertices) - 2) for p in joined_obj.data.polygons)
    bone_names = [b.name for b in arm_obj.data.bones]
    missing = [b for b in EXPECTED_BONES if b not in bone_names]
    w_sums = [sum(g.weight for g in v.groups) for v in joined_obj.data.vertices]
    corners = [joined_obj.matrix_world @ Vector(c) for c in joined_obj.bound_box]
    min_z = min(c.z for c in corners)
    max_z = max(c.z for c in corners)
    size_kb = os.path.getsize(out_glb_path) / 1024.0
    print(
        f"[validate] {out_glb_path}: {size_kb:.1f} KB, tris={tris}, "
        f"bones={len(bone_names)} (missing={missing}), "
        f"weights=[{min(w_sums):.3f}..{max(w_sums):.3f}], z=[{min_z:.3f}..{max_z:.3f}]"
    )
    if missing:
        raise RuntimeError(f"Missing required bones: {missing}")
    if not (8000 <= tris <= 25000):
        print(f"[validate] WARNING: tris={tris} outside [8000..25000]")
