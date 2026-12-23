"""End-to-end Blender 5.3.0 pipeline entrypoint driven by `assets/pals/<id>/spec.json`."""
from __future__ import annotations

import json
import os
import sys
import bpy
from mathutils import Vector

PIPELINE_DIR = os.path.dirname(os.path.abspath(__file__))
if PIPELINE_DIR not in sys.path:
    sys.path.insert(0, PIPELINE_DIR)

import rig
import plush_shader_bake as bake
import export_validate as exp


def _setup_studio_lighting(target_z: float = 0.42):
    scene = bpy.context.scene
    if scene.world is None:
        scene.world = bpy.data.worlds.new("StudioWorld")
    scene.world.use_nodes = True
    bg = next(n for n in scene.world.node_tree.nodes if n.type == "BACKGROUND")
    bg.inputs["Color"].default_value = (0.86, 0.87, 0.89, 1.0)
    bg.inputs["Strength"].default_value = 0.85

    def add_area(name, loc, energy, size, color):
        ld = bpy.data.lights.new(name=name, type="AREA")
        ld.energy = energy
        ld.size = size
        ld.color = color
        lo = bpy.data.objects.new(name, ld)
        scene.collection.objects.link(lo)
        lo.location = loc
        direction = Vector((0.0, -0.05, target_z)) - lo.location
        lo.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        return lo

    add_area("KeyLight", (1.6, -2.0, 2.1), 115.0, 1.8, (1.0, 0.96, 0.91))
    add_area("FillLight", (-2.0, -1.6, 1.2), 55.0, 2.2, (0.90, 0.94, 1.0))
    add_area("RimLight", (-1.1, 2.0, 1.6), 95.0, 1.4, (1.0, 0.94, 0.86))


def run(spec_path: str):
    spec_path = os.path.abspath(spec_path)
    pal_dir = os.path.dirname(spec_path)
    with open(spec_path, "r", encoding="utf-8") as f:
        spec = json.load(f)

    species_id = spec["species_id"]
    raw_glb = os.path.join(pal_dir, f"{species_id}_raw.glb")
    out_glb = os.path.join(pal_dir, f"{species_id}.glb")
    bake_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.dirname(pal_dir))),
        "target",
        f"{species_id}_bake",
    )

    print(f"[pipeline] Running Option-C pipeline for '{species_id}'")
    rig.clear_scene()
    meshes = rig.import_raw_glb(raw_glb)
    arm_obj = rig.build_armature(spec, meshes)
    rig.skin_meshes(spec, arm_obj, meshes)
    bake.assign_source_materials(spec, meshes)
    joined = bake.join_and_pack_uvs(
        meshes,
        arm_obj,
        int(spec["bake"]["resolution"]),
        int(spec["bake"].get("margin_px", 6)),
    )
    base_p, norm_p, orm_p = bake.bake_plush_textures(joined, spec, bake_dir)
    bake.apply_baked_plush_material(joined, base_p, norm_p, orm_p)
    _setup_studio_lighting()
    exp.export_and_validate(arm_obj, joined, out_glb)
    print(f"[pipeline] Done: {out_glb}")
    return arm_obj, joined
