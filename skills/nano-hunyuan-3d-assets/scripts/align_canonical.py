"""Reusable canonical alignment & rig validation helpers for alt+pet's Nano Banana 3 + Colab pipeline."""
from __future__ import annotations

import json
import math
import os
from mathutils import Matrix, Vector


def load_canonical_frame(repo_root: str) -> dict:
    path = os.path.join(repo_root, "assets", "pals", "canonical_frame.json")
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def measure_head_torso_center(obj, z_min: float = 0.24, z_max: float = 0.76):
    """Measures the X/Y symmetry center of head+torso slices, excluding asymmetric tails."""
    pts = [obj.matrix_world @ v.co for v in obj.data.vertices]
    slices_cx = []
    slices_cy = []
    step = 0.08
    z = z_min
    while z < z_max:
        sl = [p for p in pts if z <= p.z < z + step]
        if len(sl) >= 20:
            slices_cx.append((min(p.x for p in sl) + max(p.x for p in sl)) * 0.5)
            slices_cy.append((min(p.y for p in sl) + max(p.y for p in sl)) * 0.5)
        z += step
    if not slices_cx:
        return 0.0, 0.0
    slices_cx.sort()
    slices_cy.sort()
    mid = len(slices_cx) // 2
    return slices_cx[mid], slices_cy[mid]


def align_objects_to_canonical_center(
    objs: list,
    target_height: float = 0.850,
    target_cy: float = -0.025,
    primary_obj=None,
):
    """Translates and scales a character assembly so its head/torso centerline sits at x=0."""
    ref = primary_obj if primary_obj is not None else objs[0]
    cx, cy = measure_head_torso_center(ref)
    pts = [ref.matrix_world @ v.co for v in ref.data.vertices]
    min_z = min(p.z for p in pts)
    max_z = max(p.z for p in pts)
    cur_h = max(1e-5, max_z - min_z)
    scale = target_height / cur_h

    offset = Vector((-cx, target_cy - cy, -min_z))
    xform = Matrix.Scale(scale, 4) @ Matrix.Translation(offset)
    for o in objs:
        o.data.transform(xform)
        o.data.update()
    print(
        f"[align] shifted centerline ({cx:+.4f}, {cy:+.4f}) -> (0.0000, {target_cy:+.4f}), "
        f"min_z={min_z:+.4f} -> 0.0000, scale={scale:.4f}"
    )
    return xform


def validate_rig_contract(
    arm_obj,
    joined_obj,
    eyelid_vert_count: int,
    max_tris: int = 19500,
    has_tail: bool = True,
):
    """Validates strict altpet_rig_v1 animation & wearable compatibility invariants."""
    vg_names = {g.index: g.name for g in joined_obj.vertex_groups}
    counts = {b.name: 0 for b in arm_obj.data.bones}
    bad_sums = 0
    for v in joined_obj.data.vertices:
        wsum = sum(g.weight for g in v.groups)
        if abs(wsum - 1.0) > 1e-3:
            bad_sums += 1
        for g in v.groups:
            if g.weight > 0.05:
                counts[vg_names[g.group]] = counts.get(vg_names[g.group], 0) + 1

    tris = sum(max(0, len(p.vertices) - 2) for p in joined_obj.data.polygons)
    print(f"[rig-check] tris={tris} (max {max_tris}), bad_weight_sums={bad_sums}, has_tail={has_tail}")
    for bname, cnt in counts.items():
        print(f"  {bname:12s}: {cnt:5d} verts")

    if counts.get("root", 0) > 0:
        raise RuntimeError(f"root bone must have 0 body verts, got {counts['root']}")
    if bad_sums > 0:
        raise RuntimeError(f"{bad_sums} vertices have non-normalized weight sums")
    if tris > max_tris:
        raise RuntimeError(f"tris={tris} exceeds pal body budget {max_tris}")
    if has_tail:
        for tbone in ("tail_base", "tail_tip"):
            if counts.get(tbone, 0) == 0:
                raise RuntimeError(f"has_tail=True but {tbone} has 0 weighted verts")
    if eyelid_vert_count > 0:
        for lid in ("eyelid_l", "eyelid_r"):
            if counts.get(lid, 0) == 0:
                raise RuntimeError(f"{lid} has 0 weighted verts")
            if counts.get(lid, 0) > eyelid_vert_count:
                raise RuntimeError(
                    f"{lid} leaked onto body skin! ({counts[lid]} > {eyelid_vert_count})"
                )
    print("[rig-check] PASSED all altpet_rig_v1 invariants")


def validate_wearable_envelope(joined_obj, frame_spec: dict) -> dict:
    """Checks a joined character mesh (Blender Z-up, -Y forward) against sizing_baseline_gltf."""
    env = frame_spec.get("sizing_baseline_gltf", {})
    # Convert Blender (x, y, z) -> glTF (x, z, -y)
    pts = []
    for v in joined_obj.data.vertices:
        bw = joined_obj.matrix_world @ v.co
        pts.append((bw.x, bw.z, -bw.y))

    def _max_or_zero(vals):
        return max(vals) if vals else 0.0

    # Crown shoulder height (same band as src/render/gltf_loader.rs::crown_offset)
    crown_zone = env.get("crown_shoulder_measure_zone", {})
    ax_min, ax_max = crown_zone.get("abs_x_range", [0.08, 0.105])
    az_max = crown_zone.get("abs_z_max", 0.08)
    crown_pts = [y for x, y, z in pts if ax_min <= abs(x) <= ax_max and abs(z) < az_max]
    crown_y = _max_or_zero(crown_pts)

    # Head centerline X (head/torso band excluding low asymmetric tail)
    slice_xs = []
    y_cursor = 0.24
    while y_cursor < 0.76:
        sl = [x for x, y, _ in pts if y_cursor <= y < y_cursor + 0.08]
        if len(sl) >= 20:
            slice_xs.append((min(sl) + max(sl)) * 0.5)
        y_cursor += 0.08
    slice_xs.sort()
    center_x = slice_xs[len(slice_xs) // 2] if slice_xs else 0.0

    # Cheek half-width inside eyewear temple zone
    cheek_pts = [abs(x) for x, y, z in pts if 0.50 <= y <= 0.66 and -0.05 <= z <= 0.12]
    cheek_half_w = _max_or_zero(cheek_pts)

    # Neck half-width / half-depth at collar groove
    ny_min, ny_max = env.get("neck_groove_y_range", [0.375, 0.395])
    neck_band = [(x, z) for x, y, z in pts if ny_min <= y <= ny_max]
    neck_half_w = _max_or_zero([abs(x) for x, _ in neck_band])
    neck_half_d = _max_or_zero([abs(z) for _, z in neck_band])

    target_crown = env.get("crown_shoulder_y", 0.815)
    crown_tol = crown_zone.get("tolerance", 0.010)
    cx_tol = env.get("head_centerline_x_tolerance", 0.008)
    max_cheek = env.get("cheek_envelope_half_width_x", {}).get("z_minus_0_05_to_0_12", 0.290)
    max_neck_w = env.get("neck_max_half_width_x", 0.205)
    max_neck_d = env.get("neck_max_half_depth_z", 0.215)

    report = {
        "crown_shoulder_y": crown_y,
        "head_centerline_x": center_x,
        "cheek_half_width_x": cheek_half_w,
        "neck_half_width_x": neck_half_w,
        "neck_half_depth_z": neck_half_d,
        "checks": {
            "crown_shoulder": abs(crown_y - target_crown) <= crown_tol,
            "centerline_x": abs(center_x) <= cx_tol,
            "cheek_width": cheek_half_w <= max_cheek,
            "neck_width": neck_half_w <= max_neck_w,
            "neck_depth": neck_half_d <= max_neck_d,
        },
    }
    print(
        f"[envelope] crown_y={crown_y:.3f} (target {target_crown:.3f}±{crown_tol:.3f}) | "
        f"center_x={center_x:+.4f} (±{cx_tol:.3f}) | cheek_hw={cheek_half_w:.3f} (<={max_cheek:.3f}) | "
        f"neck_hw={neck_half_w:.3f} (<={max_neck_w:.3f}) | neck_hd={neck_half_d:.3f} (<={max_neck_d:.3f})"
    )
    failed = [k for k, ok in report["checks"].items() if not ok]
    if failed:
        print(f"[envelope] WARNING outside baseline: {failed}")
    else:
        print("[envelope] PASSED all sizing_baseline_gltf wearable fit checks")
    return report
