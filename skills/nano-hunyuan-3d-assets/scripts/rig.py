"""Reusable 16-bone universal skeleton (`altpet_rig_v1`) builder and rigid cleanup."""
from __future__ import annotations

import math
import bpy
from mathutils import Vector

BONE_ORDER = [
    ("root", None),
    ("pelvis", "root"),
    ("spine", "pelvis"),
    ("chest", "spine"),
    ("neck", "chest"),
    ("head", "neck"),
    ("ear_l", "head"),
    ("ear_r", "head"),
    ("eyelid_l", "head"),
    ("eyelid_r", "head"),
    ("shoulder_l", "chest"),
    ("paw_l", "shoulder_l"),
    ("shoulder_r", "chest"),
    ("paw_r", "shoulder_r"),
    ("tail_base", "pelvis"),
    ("tail_tip", "tail_base"),
]

HEAD_RIGID_PREFIXES = (
    "eye_",
    "shine_",
    "nose",
    "mouth_",
    "whisker_",
    "brow_",
    "blush_",
    "ear_inner_",
)


def gltf_to_blender(pt):
    """Converts glTF Y-up (+Z forward) coordinates to Blender Z-up (-Y forward)."""
    return Vector((float(pt[0]), -float(pt[2]), float(pt[1])))


def clear_scene():
    for obj in list(bpy.data.objects):
        bpy.data.objects.remove(obj, do_unlink=True)
    for col in (
        bpy.data.meshes,
        bpy.data.armatures,
        bpy.data.materials,
        bpy.data.lights,
        bpy.data.cameras,
    ):
        for block in list(col):
            if block.users == 0:
                col.remove(block)


def import_raw_glb(raw_glb_path: str):
    bpy.ops.import_scene.gltf(filepath=raw_glb_path)
    meshes = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    if not meshes:
        raise RuntimeError(f"No mesh objects found after importing {raw_glb_path}")
    # Ensure clean object names without trailing numeric suffixes from glTF importer
    for obj in meshes:
        base = obj.name.split(".")[0]
        if base != obj.name and base not in bpy.data.objects:
            obj.name = base
    bpy.ops.object.select_all(action="DESELECT")
    for obj in meshes:
        obj.select_set(True)
    bpy.ops.object.make_single_user(type="SELECTED_OBJECTS", object=True, obdata=True)
    bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)
    return meshes


def _bone_head_positions(landmarks: dict, meshes: list) -> dict[str, Vector]:
    pos = {}
    for name, _ in BONE_ORDER:
        if name in landmarks:
            pos[name] = gltf_to_blender(landmarks[name])
    # Full lids rotate from behind the eye. Legacy lids pivot at its center.
    by_name = {m.name: m for m in meshes}
    for eye_name, lid_name in (("eye_l", "eyelid_l"), ("eye_r", "eyelid_r")):
        if eye_name in by_name:
            eye_obj = by_name[eye_name]
            corners = [eye_obj.matrix_world @ Vector(c) for c in eye_obj.bound_box]
            center = sum(corners, Vector((0.0, 0.0, 0.0))) / 8.0
            pos[lid_name] = center + gltf_to_blender(landmarks.get("lid_pivot_offset", (0, 0, 0)))
    return pos


def build_armature(spec: dict, meshes: list):
    landmarks = spec["landmarks"]
    heads = _bone_head_positions(landmarks, meshes)

    arm_data = bpy.data.armatures.new("altpet_rig_v1")
    arm_obj = bpy.data.objects.new("altpet_rig_v1", arm_data)
    bpy.context.scene.collection.objects.link(arm_obj)
    bpy.context.view_layer.objects.active = arm_obj
    bpy.ops.object.mode_set(mode="EDIT")

    edit_bones = {}
    for name, parent_name in BONE_ORDER:
        b = arm_data.edit_bones.new(name)
        head = heads[name]
        b.head = head
        # Give each bone a clean deterministic tail pointing toward its primary child or outward
        if name == "root":
            b.tail = head + Vector((0.0, 0.0, 0.12))
        elif name in ("pelvis", "spine", "chest", "neck"):
            next_child = {
                "pelvis": "spine",
                "spine": "chest",
                "chest": "neck",
                "neck": "head",
            }[name]
            b.tail = heads[next_child]
        elif name == "head":
            b.tail = head + Vector((0.0, 0.0, 0.18))
        elif name == "ear_l":
            b.tail = head + Vector((-0.03, 0.0, 0.06))
        elif name == "ear_r":
            b.tail = head + Vector((0.03, 0.0, 0.06))
        elif name in ("eyelid_l", "eyelid_r"):
            b.tail = head + Vector((0.0, -0.045, 0.0))
        elif name == "shoulder_l":
            b.tail = heads["paw_l"]
        elif name == "shoulder_r":
            b.tail = heads["paw_r"]
        elif name in ("paw_l", "paw_r"):
            b.tail = head + Vector((0.0, -0.05, 0.0))
        elif name == "tail_base":
            b.tail = heads["tail_tip"]
        elif name == "tail_tip":
            b.tail = head + Vector((0.06, -0.05, 0.0))
        else:
            b.tail = head + Vector((0.0, 0.0, 0.05))
        if (b.tail - b.head).length < 0.01:
            b.tail = b.head + Vector((0.0, 0.0, 0.04))
        b.use_deform = True
        if parent_name is not None:
            b.parent = edit_bones[parent_name]
        edit_bones[name] = b

    bpy.ops.object.mode_set(mode="OBJECT")
    return arm_obj


def _assign_rigid_weight(obj, arm_obj, bone_name: str):
    obj.vertex_groups.clear()
    vg = obj.vertex_groups.new(name=bone_name)
    vg.add(list(range(len(obj.data.vertices))), 1.0, "REPLACE")
    mod = next((m for m in obj.modifiers if m.type == "ARMATURE"), None)
    if mod is None:
        mod = obj.modifiers.new(name="Armature", type="ARMATURE")
    mod.object = arm_obj
    obj.parent = arm_obj
    obj.matrix_parent_inverse = arm_obj.matrix_world.inverted()


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    t = max(0.0, min(1.0, (x - edge0) / max(1e-6, edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def _dist_point_segment(p: Vector, a: Vector, b: Vector) -> float:
    ab = b - a
    denom = ab.length_squared
    if denom < 1e-8:
        return (p - a).length
    t = max(0.0, min(1.0, (p - a).dot(ab) / denom))
    return (p - (a + ab * t)).length


def _ear_side_mask(anchor_x, side_x):
    # Narrow the weight transition only for close-set crown feathers.
    if abs(anchor_x) < 0.145:
        return _smoothstep(abs(anchor_x) * 0.55, abs(anchor_x), side_x)
    return _smoothstep(0.115, 0.145, side_x)


def _assign_smooth_anatomical_weights(body_obj, arm_obj, jaw_offset=0.0, low_curl=False):
    """Deterministic anatomical smooth skinning (Blender Z-up, -Y forward).
    Produces silky-smooth plush deformation with planted feet, zero chin pulling,
    and zero cheek creases during sleep, typing taps, ear twitches, and tail wags.
    """
    body_obj.vertex_groups.clear()
    bone_names = [name for name, _ in BONE_ORDER if name not in ("eyelid_l", "eyelid_r")]
    vgs = {name: body_obj.vertex_groups.new(name=name) for name in bone_names}

    heads = {b.name: arm_obj.matrix_world @ b.head_local for b in arm_obj.data.bones}
    mesh = body_obj.data

    for v in mesh.vertices:
        p = body_obj.matrix_world @ v.co
        x, y, z = p.x, p.y, p.z
        w = {}

        # Base vertical spine chain: pelvis -> spine -> chest -> neck -> head
        # A low muzzle needs to follow the head down into the sleep pose.
        jaw_z = z + jaw_offset
        t_head = _smoothstep(0.44, 0.54, jaw_z)
        t_neck = _smoothstep(0.41, 0.49, jaw_z) * (1.0 - t_head)
        t_chest = _smoothstep(0.28, 0.40, z) * (1.0 - _smoothstep(0.42, 0.50, jaw_z))
        t_spine = _smoothstep(0.14, 0.25, z) * (1.0 - _smoothstep(0.30, 0.40, z))
        t_pelvis = 1.0 - _smoothstep(0.16, 0.28, z)
        w["pelvis"] = t_pelvis
        w["spine"] = t_spine
        w["chest"] = t_chest
        w["neck"] = t_neck
        w["head"] = t_head

        # Ears (distance-aware so both low round otter ears and tall pointed cat ears work cleanly)
        ear_l_h = heads["ear_l"]
        ear_r_h = heads["ear_r"]
        if z > min(ear_l_h.z, ear_r_h.z) - 0.075:
            d_ear_l = (p - ear_l_h).length
            d_ear_r = (p - ear_r_h).length
            ear_l_m = (
                _ear_side_mask(ear_l_h.x, -x)
                * _smoothstep(ear_l_h.z - 0.075, ear_l_h.z - 0.025, z)
                * (1.0 - _smoothstep(0.085, 0.135, d_ear_l))
            )
            ear_r_m = (
                _ear_side_mask(ear_r_h.x, x)
                * _smoothstep(ear_r_h.z - 0.075, ear_r_h.z - 0.025, z)
                * (1.0 - _smoothstep(0.085, 0.135, d_ear_r))
            )
            if ear_l_m > 1e-4:
                w["ear_l"] = ear_l_m * 0.90
                w["head"] *= 1.0 - ear_l_m * 0.90
            if ear_r_m > 1e-4:
                w["ear_r"] = ear_r_m * 0.90
                w["head"] *= 1.0 - ear_r_m * 0.90

        # Tail (universal segment distance: handles low curled otter tail AND raised curved cat tail)
        tb = heads["tail_base"]
        tt = heads["tail_tip"]
        d_tail = _dist_point_segment(p, tb, tt)
        in_tail_zone = (y > 0.09 and z < 0.48) or (x > 0.215 and y > -0.02 and z < 0.48)
        if low_curl:
            # The tip wraps past the hip, well forward of the base-to-tip chord.
            in_tail_zone = x > 0.12 and z < 0.26
            d_tail = 0.0
        if in_tail_zone and d_tail < 0.155:
            behind_m = _smoothstep(0.085, 0.165, y)
            side_m = _smoothstep(0.205, 0.265, x) * _smoothstep(-0.02, 0.06, y)
            if low_curl:
                behind_m *= _smoothstep(0.12, 0.23, x)
                side_m = _smoothstep(0.234, 0.29, x)
            tail_z_m = 1.0 - _smoothstep(0.42, 0.50, z)
            tail_m = max(behind_m, side_m) * tail_z_m * (1.0 - _smoothstep(0.095, 0.155, d_tail))
            if tail_m > 1e-4:
                seg = tt - tb
                denom = max(1e-6, seg.length_squared)
                proj = max(0.0, min(1.0, (p - tb).dot(seg) / denom))
                tip_t = _smoothstep(0.18, 0.92, proj)
                for k in list(w.keys()):
                    w[k] *= 1.0 - tail_m
                w["tail_base"] = tail_m * (1.0 - tip_t * 0.85)
                w["tail_tip"] = tail_m * (tip_t * 0.85)

        # Front arms (strictly mid-torso z in [0.19, 0.455] and outside core belly/prop cylinder)
        if 0.185 < z < 0.46:
            arm_z = _smoothstep(0.185, 0.24, z) * (1.0 - _smoothstep(0.405, 0.455, jaw_z))
            for side, sh_name, pw_name in (
                (-1.0, "shoulder_l", "paw_l"),
                (1.0, "shoulder_r", "paw_r"),
            ):
                if x * side < 0.04:
                    continue
                d_arm = _dist_point_segment(p, heads[sh_name], heads[pw_name])
                # Outer arm OR forward-reaching mitten hand (reaches 1.0 on limb core so it pivots cleanly instead of inflating!)
                outer_arm = _smoothstep(0.105, 0.145, x * side)
                front_paw = _smoothstep(0.125, 0.165, -y) * _smoothstep(0.065, 0.098, x * side)
                arm_m = arm_z * max(outer_arm, front_paw) * (1.0 - _smoothstep(0.078, 0.118, d_arm))
                # Softly boost limb core so fused Hunyuan3D-2 arms lift crisply instead of stretching
                arm_m = min(1.0, arm_m * 1.25)
                if arm_m > 1e-4:
                    paw_t = _smoothstep(0.085, 0.175, -y)
                    for k in list(w.keys()):
                        w[k] *= 1.0 - arm_m
                    w[sh_name] = arm_m * (1.0 - paw_t * 0.80)
                    w[pw_name] = arm_m * (paw_t * 0.80)

        # Keep top 4 weights and normalize to 1.0
        top = sorted([(k, val) for k, val in w.items() if val > 1e-4], key=lambda kv: -kv[1])[:4]
        if not top:
            top = [("pelvis", 1.0)]
        total = sum(val for _, val in top)
        for k, val in top:
            vgs[k].add([v.index], val / total, "REPLACE")

    mod = next((m for m in body_obj.modifiers if m.type == "ARMATURE"), None)
    if mod is None:
        mod = body_obj.modifiers.new(name="Armature", type="ARMATURE")
    mod.object = arm_obj
    body_obj.parent = arm_obj
    body_obj.matrix_parent_inverse = arm_obj.matrix_world.inverted()
    print(f"[rig] assigned smooth anatomical weights to body ({len(mesh.vertices)} verts)")


def skin_meshes(spec: dict, arm_obj, meshes: list):
    prop_cfg = spec.get("signature_prop", {})
    prop_name = prop_cfg.get("name", "clam_shell")
    prop_bone = prop_cfg.get("attached_bone", "chest")

    body_obj = next((m for m in meshes if m.name == "body"), None)
    if body_obj is None:
        raise RuntimeError("Expected a mesh named 'body' from Sculta raw GLB")

    landmarks = spec["landmarks"]
    _assign_smooth_anatomical_weights(body_obj, arm_obj, landmarks.get("jaw_offset", 0.0),
                                     landmarks.get("low_curl", False))

    for obj in meshes:
        if obj == body_obj:
            continue
        if obj.name in spec.get("rigid_parts", {}):
            _assign_rigid_weight(obj, arm_obj, spec["rigid_parts"][obj.name])
        elif obj.name == "eyelid_l":
            _assign_rigid_weight(obj, arm_obj, "eyelid_l")
        elif obj.name == "eyelid_r":
            _assign_rigid_weight(obj, arm_obj, "eyelid_r")
        elif obj.name == prop_name:
            _assign_rigid_weight(obj, arm_obj, prop_bone)
        elif obj.name.startswith(HEAD_RIGID_PREFIXES):
            _assign_rigid_weight(obj, arm_obj, "head")
        else:
            _assign_rigid_weight(obj, arm_obj, "chest")

    print(f"[rig] skinned {len(meshes)} meshes to altpet_rig_v1 (16 bones)")
    return body_obj


def _attach_armature(obj, arm_obj):
    mod = next((m for m in obj.modifiers if m.type == "ARMATURE"), None)
    if mod is None:
        mod = obj.modifiers.new(name="Armature", type="ARMATURE")
    mod.object = arm_obj
    obj.parent = arm_obj
    obj.matrix_parent_inverse = arm_obj.matrix_world.inverted()


def _assign_two_bone_segment_weights(obj, arm_obj, bone_a: str, bone_b: str, tip_start: float = 0.18, tip_end: float = 0.92, max_b_weight: float = 0.85):
    """Smoothly weights a watertight sub-part strictly across two bones along their segment."""
    obj.vertex_groups.clear()
    vg_a = obj.vertex_groups.new(name=bone_a)
    vg_b = obj.vertex_groups.new(name=bone_b)

    heads = {b.name: arm_obj.matrix_world @ b.head_local for b in arm_obj.data.bones}
    pa = heads[bone_a]
    pb = heads[bone_b]
    seg = pb - pa
    denom = max(1e-6, seg.length_squared)

    for v in obj.data.vertices:
        p = obj.matrix_world @ v.co
        proj = max(0.0, min(1.0, (p - pa).dot(seg) / denom))
        wb = _smoothstep(tip_start, tip_end, proj) * max_b_weight
        wa = 1.0 - wb
        if wa > 1e-4:
            vg_a.add([v.index], wa, "REPLACE")
        if wb > 1e-4:
            vg_b.add([v.index], wb, "REPLACE")

    _attach_armature(obj, arm_obj)


def _assign_head_shell_weights(head_obj, arm_obj):
    """Weights head_shell to head with local ear_l/ear_r falloff only near ear pivots."""
    head_obj.vertex_groups.clear()
    vg_head = head_obj.vertex_groups.new(name="head")
    vg_ear_l = head_obj.vertex_groups.new(name="ear_l")
    vg_ear_r = head_obj.vertex_groups.new(name="ear_r")

    heads = {b.name: arm_obj.matrix_world @ b.head_local for b in arm_obj.data.bones}
    ear_l_h = heads["ear_l"]
    ear_r_h = heads["ear_r"]

    for v in head_obj.data.vertices:
        p = head_obj.matrix_world @ v.co
        x, z = p.x, p.z
        w_head = 1.0
        w_ear_l = 0.0
        w_ear_r = 0.0
        if z > min(ear_l_h.z, ear_r_h.z) - 0.075:
            d_ear_l = (p - ear_l_h).length
            d_ear_r = (p - ear_r_h).length
            ear_l_m = (
                _ear_side_mask(ear_l_h.x, -x)
                * _smoothstep(ear_l_h.z - 0.075, ear_l_h.z - 0.025, z)
                * (1.0 - _smoothstep(0.085, 0.135, d_ear_l))
            )
            ear_r_m = (
                _ear_side_mask(ear_r_h.x, x)
                * _smoothstep(ear_r_h.z - 0.075, ear_r_h.z - 0.025, z)
                * (1.0 - _smoothstep(0.085, 0.135, d_ear_r))
            )
            if ear_l_m > 1e-4:
                w_ear_l = ear_l_m * 0.90
                w_head *= 1.0 - w_ear_l
            if ear_r_m > 1e-4:
                w_ear_r = ear_r_m * 0.90
                w_head *= 1.0 - w_ear_r

        total = max(1e-6, w_head + w_ear_l + w_ear_r)
        if w_head > 1e-4:
            vg_head.add([v.index], w_head / total, "REPLACE")
        if w_ear_l > 1e-4:
            vg_ear_l.add([v.index], w_ear_l / total, "REPLACE")
        if w_ear_r > 1e-4:
            vg_ear_r.add([v.index], w_ear_r / total, "REPLACE")

    _attach_armature(head_obj, arm_obj)


def _assign_torso_shell_weights(torso_obj, arm_obj):
    """Weights torso_shell smoothly across pelvis -> spine -> chest -> neck only."""
    torso_obj.vertex_groups.clear()
    vgs = {name: torso_obj.vertex_groups.new(name=name) for name in ("pelvis", "spine", "chest", "neck")}

    for v in torso_obj.data.vertices:
        p = torso_obj.matrix_world @ v.co
        z = p.z
        w = {
            "pelvis": 1.0 - _smoothstep(0.16, 0.28, z),
            "spine": _smoothstep(0.14, 0.25, z) * (1.0 - _smoothstep(0.30, 0.40, z)),
            "chest": _smoothstep(0.28, 0.37, z) * (1.0 - _smoothstep(0.37, 0.42, z)),
            "neck": _smoothstep(0.35, 0.40, z),
        }
        top = [(k, val) for k, val in w.items() if val > 1e-4]
        if not top:
            top = [("pelvis", 1.0)]
        total = sum(val for _, val in top)
        for k, val in top:
            vgs[k].add([v.index], val / total, "REPLACE")

    _attach_armature(torso_obj, arm_obj)


def _assign_continuous_body_weights(body_obj, arm_obj, neck_z_range=(0.350, 0.412)):
    """Weights continuous head+neck+torso+feet `body` mesh across pelvis->spine->chest->neck->head + ears.

    Concentrates the `chest -> neck -> head` transition inside `neck_z_range` so cheeks/face/skull
    above `neck_z_range[1]` stay 100% rigid on `head` while petting lifts/tilts organically with
    zero gap or detached-head seam.
    """
    nz0, nz1 = neck_z_range
    nmid = 0.5 * (nz0 + nz1)
    body_obj.vertex_groups.clear()
    vgs = {
        name: body_obj.vertex_groups.new(name=name)
        for name in ("pelvis", "spine", "chest", "neck", "head", "ear_l", "ear_r")
    }
    heads = {b.name: arm_obj.matrix_world @ b.head_local for b in arm_obj.data.bones}
    ear_l_h = heads["ear_l"]
    ear_r_h = heads["ear_r"]

    for v in body_obj.data.vertices:
        p = body_obj.matrix_world @ v.co
        x, z = p.x, p.z
        w_pel = 1.0 - _smoothstep(0.16, 0.28, z)
        w_spn = _smoothstep(0.14, 0.25, z) * (1.0 - _smoothstep(0.29, 0.36, z))
        w_chs = _smoothstep(0.27, 0.34, z) * (1.0 - _smoothstep(nz0 + 0.005, nmid + 0.009, z))
        w_nck = _smoothstep(nz0, nmid - 0.003, z) * (1.0 - _smoothstep(nmid + 0.001, nz1, z))
        w_head = _smoothstep(nmid - 0.001, nz1, z)
        w_ear_l = 0.0
        w_ear_r = 0.0
        if w_head > 1e-4 and z > min(ear_l_h.z, ear_r_h.z) - 0.075:
            d_ear_l = (p - ear_l_h).length
            d_ear_r = (p - ear_r_h).length
            ear_l_m = (
                _ear_side_mask(ear_l_h.x, -x)
                * _smoothstep(ear_l_h.z - 0.075, ear_l_h.z - 0.025, z)
                * (1.0 - _smoothstep(0.085, 0.135, d_ear_l))
            )
            ear_r_m = (
                _ear_side_mask(ear_r_h.x, x)
                * _smoothstep(ear_r_h.z - 0.075, ear_r_h.z - 0.025, z)
                * (1.0 - _smoothstep(0.085, 0.135, d_ear_r))
            )
            if ear_l_m > 1e-4:
                w_ear_l = w_head * ear_l_m * 0.90
                w_head -= w_ear_l
            if ear_r_m > 1e-4:
                w_ear_r = w_head * ear_r_m * 0.90
                w_head -= w_ear_r

        ws = [
            (k, val)
            for k, val in (
                ("pelvis", w_pel),
                ("spine", w_spn),
                ("chest", w_chs),
                ("neck", w_nck),
                ("head", w_head),
                ("ear_l", w_ear_l),
                ("ear_r", w_ear_r),
            )
            if val > 1e-4
        ]
        if not ws:
            ws = [("pelvis", 1.0)]
        tot = sum(val for _, val in ws)
        for k, val in ws:
            vgs[k].add([v.index], val / tot, "REPLACE")

    _attach_armature(body_obj, arm_obj)


def skin_modular_pet(arm_obj, parts: dict):
    """Deterministic zero-stretch skinning for Option-C v10 altpet_rig_v1 species assemblies.

    Recommended (frozen v3 baseline — seamless connected neck during petting):
      `body` (continuous head+neck+torso+feet), `arm_l`, `arm_r`, `signature_prop`,
      `eyelid_l`, `eyelid_r`, plus optional `tail` and `head_rigid` (eyes/nose/whiskers).

    Also supports legacy split assemblies providing `head_shell` + `torso_shell` instead of `body`.
    """
    common_required = ("arm_l", "arm_r", "signature_prop", "eyelid_l", "eyelid_r")
    missing = [k for k in common_required if parts.get(k) is None]
    has_body = parts.get("body") is not None
    has_split = parts.get("head_shell") is not None and parts.get("torso_shell") is not None
    if not has_body and not has_split:
        missing.append("body (or head_shell + torso_shell)")
    if missing:
        raise RuntimeError(f"skin_modular_pet missing required part(s): {missing}")

    if has_body:
        _assign_continuous_body_weights(parts["body"], arm_obj)
        skinned_count = len(common_required) + 1
    else:
        _assign_head_shell_weights(parts["head_shell"], arm_obj)
        _assign_torso_shell_weights(parts["torso_shell"], arm_obj)
        skinned_count = len(common_required) + 2

    _assign_two_bone_segment_weights(parts["arm_l"], arm_obj, "shoulder_l", "paw_l", tip_start=0.22, tip_end=0.92, max_b_weight=0.80)
    _assign_two_bone_segment_weights(parts["arm_r"], arm_obj, "shoulder_r", "paw_r", tip_start=0.22, tip_end=0.92, max_b_weight=0.80)
    _assign_rigid_weight(parts["signature_prop"], arm_obj, "chest")
    _assign_rigid_weight(parts["eyelid_l"], arm_obj, "eyelid_l")
    _assign_rigid_weight(parts["eyelid_r"], arm_obj, "eyelid_r")

    tail_obj = parts.get("tail")
    if tail_obj is not None:
        _assign_two_bone_segment_weights(tail_obj, arm_obj, "tail_base", "tail_tip", tip_start=0.18, tip_end=0.92, max_b_weight=0.85)
        skinned_count += 1

    for obj in parts.get("head_rigid") or ():
        _assign_rigid_weight(obj, arm_obj, "head")
        skinned_count += 1

    mode = "continuous-body" if has_body else "split-head-torso"
    print(f"[rig] modularly skinned {skinned_count} sub-parts to altpet_rig_v1 ({mode}, tail={'yes' if tail_obj else 'none'})")
