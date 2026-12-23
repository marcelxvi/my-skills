"""Frozen reusable Option-C v10 plush pipeline kit for all alt+pet species.

Captures every hard-won lesson from Otter v5–v10 into species-agnostic, deterministic helpers:
  1. 3-view white-background border flood-fill RGBA cutout (NO rembg on light plush fur!)
     + 3px-eroded EDT edge bleeding + head-band silhouette measurement for 0.0 px projection alignment.
  2. Continuous watertight `body` (head + plush neck + torso + sitting feet — never bisect the neck!)
     with rear-only tail deletion (front sitting feet untouched!) and smooth pear flank/belly cleanup.
  3. Separate watertight `arm_l`/`arm_r`, `tail` (embedded center-back ball-joint root), `signature_prop`,
     raycast-seated 3D `whiskers`, and singularity-free spherical-band `eyelid_l`/`eyelid_r` shells
     anchored relative to 5x5 geometric raycast `true_front_y`.
  4. Shared 1024x1024 PBR atlas baking (`base_color`, MikkTSpace `normal`, `orm` R=AO/G=Rough/B=Sheen)
     with head-bounds `map_u.clamp=False`, sRGB->linear sampling, overlapping belly/flank masks,
     and clean Cycles AO (`ao_floor=0.56`, high-poly hidden).
"""
from __future__ import annotations

import collections
import json
import math
import os


# ---------------------------------------------------------------------------
# 1. Pure Python / Pillow / SciPy 3-View Cutout & Edge-Bleed Preprocessor
# ---------------------------------------------------------------------------

def flood_fill_rgba(in_path: str, out_rgba_path: str, bg_tol: int = 22) -> tuple[int, int]:
    """Border-flood-fills near-white background to alpha=0 while preserving interior catchlights/whiskers."""
    import numpy as np
    from PIL import Image

    img = Image.open(in_path).convert("RGB")
    arr = np.array(img, dtype=np.uint8)
    h, w, _ = arr.shape
    thresh = 255 - bg_tol
    is_bg_cand = (arr[:, :, 0] >= thresh) & (arr[:, :, 1] >= thresh) & (arr[:, :, 2] >= thresh)

    visited = np.zeros((h, w), dtype=bool)
    q = collections.deque()
    for x in range(w):
        if is_bg_cand[0, x]:
            visited[0, x] = True
            q.append((0, x))
        if is_bg_cand[h - 1, x]:
            visited[h - 1, x] = True
            q.append((h - 1, x))
    for y in range(h):
        if is_bg_cand[y, 0] and not visited[y, 0]:
            visited[y, 0] = True
            q.append((y, 0))
        if is_bg_cand[y, w - 1] and not visited[y, w - 1]:
            visited[y, w - 1] = True
            q.append((y, w - 1))

    while q:
        cy, cx = q.popleft()
        for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
            if 0 <= ny < h and 0 <= nx < w and not visited[ny, nx] and is_bg_cand[ny, nx]:
                visited[ny, nx] = True
                q.append((ny, nx))

    alpha = np.where(visited, 0, 255).astype(np.uint8)
    rgba = np.dstack([arr, alpha])
    os.makedirs(os.path.dirname(os.path.abspath(out_rgba_path)), exist_ok=True)
    Image.fromarray(rgba, mode="RGBA").save(out_rgba_path)
    return w, h


def make_edge_bled(rgba_path: str, out_bled_path: str, erode_px: int = 3) -> None:
    """Erodes alpha mask and bleeds nearest foreground RGB via EDT to eliminate white projection halos."""
    import numpy as np
    from PIL import Image
    from scipy.ndimage import binary_erosion, distance_transform_edt

    rgba = np.array(Image.open(rgba_path).convert("RGBA"), dtype=np.uint8)
    rgb = rgba[:, :, :3].copy()
    mask = rgba[:, :, 3] > 128
    if erode_px > 0:
        mask = binary_erosion(mask, iterations=erode_px)
    if not mask.any():
        raise RuntimeError(f"Foreground mask is empty after erosion for {rgba_path}")
    _, indices = distance_transform_edt(~mask, return_indices=True)
    bled = rgb[indices[0], indices[1]]
    os.makedirs(os.path.dirname(os.path.abspath(out_bled_path)), exist_ok=True)
    Image.fromarray(bled, mode="RGB").save(out_bled_path)


def measure_head_silhouette_bounds(rgba_path: str) -> dict:
    """Measures full & head-band (top 50% of silhouette height, excluding tail) pixel bounds."""
    import numpy as np
    from PIL import Image

    im = Image.open(rgba_path).convert("RGBA")
    w, h = im.size
    a = np.array(im)[:, :, 3] > 128
    ys, xs = np.where(a)
    if len(xs) == 0:
        raise RuntimeError(f"No opaque foreground pixels in {rgba_path}")
    y_min, y_max = int(ys.min()), int(ys.max())
    head_y_max = int(y_min + 0.50 * (y_max - y_min))
    _, hxs = np.where(a[:head_y_max, :])
    hx_min, hx_max = int(hxs.min()), int(hxs.max())
    return {
        "image_size": [w, h],
        "full_x": [int(xs.min()), int(xs.max())],
        "full_y": [y_min, y_max],
        "head_x": [hx_min, hx_max],
        "head_cx": round(0.5 * (hx_min + hx_max), 2),
        "head_w": int(hx_max - hx_min),
    }


def prepare_3view_inputs(
    front_src: str,
    side_left_src: str,
    back_src: str,
    out_dir: str,
    bg_tol: int = 22,
    erode_px: int = 3,
    back_ay_override: tuple[int, int] | None = None,
) -> dict:
    """Creates hero_{front,side_left,back}_{rgba,bled}.png and input_bounds.json."""
    os.makedirs(out_dir, exist_ok=True)
    views = {}
    for key, src in (("front", front_src), ("side_left", side_left_src), ("back", back_src)):
        rgba_out = os.path.join(out_dir, f"hero_{key}_rgba.png")
        bled_out = os.path.join(out_dir, f"hero_{key}_bled.png")
        flood_fill_rgba(src, rgba_out, bg_tol=bg_tol)
        make_edge_bled(rgba_out, bled_out, erode_px=erode_px)
        b = measure_head_silhouette_bounds(rgba_out)
        b["rgba_path"] = rgba_out
        b["bled_path"] = bled_out
        if key == "back" and back_ay_override is not None:
            b["proj_ay"] = [int(back_ay_override[0]), int(back_ay_override[1])]
        else:
            b["proj_ay"] = list(b["full_y"])
        views[key] = b

    bounds_path = os.path.join(out_dir, "input_bounds.json")
    with open(bounds_path, "w", encoding="utf-8") as f:
        json.dump(views, f, indent=2)
    print(f"[prep] wrote 3-view cutouts, edge-bled maps & bounds -> {bounds_path}")
    return views


# ---------------------------------------------------------------------------
# 2. Math & Blender 5.3 Geometry Helpers
# ---------------------------------------------------------------------------

def smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge0 == edge1:
        return 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def tri_count(obj) -> int:
    return sum(max(0, len(p.vertices) - 2) for p in obj.data.polygons)


def make_copy(obj, name: str):
    import bpy

    dup = obj.copy()
    dup.data = obj.data.copy()
    dup.name = name
    bpy.context.scene.collection.objects.link(dup)
    return dup


def decimate_and_triangulate(obj, target_tris: int) -> None:
    import bpy

    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    bpy.context.view_layer.objects.active = obj
    cur = tri_count(obj)
    if cur > target_tris:
        mod = obj.modifiers.new("Decimate", type="DECIMATE")
        mod.ratio = max(0.002, float(target_tris) / max(1.0, float(cur)))
        bpy.ops.object.modifier_apply(modifier=mod.name)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.quads_convert_to_tris()
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.shade_smooth()


def ensure_outward_normals(obj) -> float:
    """Recalculates outward normals and verifies strictly positive signed volume."""
    import bmesh

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.faces.ensure_lookup_table()
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    vol = bm.calc_volume(signed=True)
    if vol < 0.0:
        bmesh.ops.reverse_faces(bm, faces=bm.faces[:])
        vol = bm.calc_volume(signed=True)
    nm_edges = sum(1 for e in bm.edges if not e.is_manifold)
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()
    print(f"[normals] {obj.name}: vol={vol:+.6f}, non_manifold_edges={nm_edges}")
    if vol <= 0.0:
        raise RuntimeError(f"{obj.name} has non-positive signed volume {vol:.6f}")
    return vol


def smooth_cheek_whisker_grooves(
    obj,
    x_range: tuple[float, float] = (0.06, 0.18),
    y_max: float = -0.17,
    z_range: tuple[float, float] = (0.44, 0.54),
    iters: int = 12,
    factor: float = 0.55,
) -> None:
    """Softens tiny baked-in sculpted whisker creases so 3D ivory whiskers read cleanly."""
    import bmesh

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    verts = [
        v for v in bm.verts
        if x_range[0] <= abs(v.co.x) <= x_range[1]
        and v.co.y < y_max
        and z_range[0] <= v.co.z <= z_range[1]
    ]
    if verts:
        for _ in range(iters):
            bmesh.ops.smooth_vert(bm, verts=verts, factor=factor, use_axis_x=True, use_axis_y=True, use_axis_z=True)
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()


def _keep_largest_component(bm) -> None:
    import bmesh

    visited = set()
    components = []
    for v in bm.verts:
        if v in visited:
            continue
        comp = []
        stack = [v]
        visited.add(v)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for e in cur.link_edges:
                nb = e.other_vert(cur)
                if nb not in visited:
                    visited.add(nb)
                    stack.append(nb)
        components.append(comp)
    if len(components) > 1:
        components.sort(key=len, reverse=True)
        drop = [v for c in components[1:] for v in c]
        bmesh.ops.delete(bm, geom=drop, context="VERTS")


def extract_continuous_body(
    hi_raw,
    target_tris: int = 12400,
    has_tail: bool = True,
    tail_ellipse: tuple[float, float] = (0.220, 0.228),
    tail_cut_y_min: float = 0.14,
    belly_clean: bool = True,
    tail_side_limit=None,
):
    """Extracts ONE continuous watertight `body` (head + plush neck + torso + sitting feet).

    NEVER bisects the neck so petting lifts/tilts organically with zero detached-head seam.
    If `has_tail=True`, deletes the tail strictly at the rear (keeping front sitting feet untouched)
    and caps the opening into a smooth rounded lower-back dome.
    """
    import bmesh

    body = make_copy(hi_raw, "body")
    bm = bmesh.new()
    bm.from_mesh(body.data)
    bm.verts.ensure_lookup_table()

    if has_tail:
        rx, ry = tail_ellipse
        tail_del = [
            v for v in bm.verts
            if v.co.z < 0.215
            and (
                (v.co.y > tail_cut_y_min and ((v.co.x / rx) ** 2 + ((v.co.y - 0.015) / ry) ** 2 > 1.0))
                or (v.co.x > 0.245 and v.co.y > -0.02)
                or (tail_side_limit is not None and v.co.x > tail_side_limit)
            )
        ]
        if tail_del:
            bmesh.ops.delete(bm, geom=tail_del, context="VERTS")
        _keep_largest_component(bm)
        bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-4)

        tail_boundary = [e for e in bm.edges if e.is_boundary]
        if tail_boundary:
            # Fill each loop separately. A single projected triangle fill across
            # multiple rear openings can bridge loops or leave open boundaries.
            filled = bmesh.ops.holes_fill(bm, edges=tail_boundary, sides=0)
            bmesh.ops.triangulate(bm, faces=filled["faces"])

        back_smooth = [v for v in bm.verts if v.co.z < 0.22 and (v.co.y > tail_cut_y_min or v.co.x > 0.18)]
        if back_smooth:
            for _ in range(35):
                bmesh.ops.smooth_vert(bm, verts=back_smooth, factor=0.52, use_axis_x=True, use_axis_y=True, use_axis_z=True)

    if belly_clean:
        for v in bm.verts:
            p = v.co
            if 0.185 <= p.z <= 0.370 and p.y < -0.04:
                r_x = 0.168 + 0.042 * smoothstep(0.35, 0.16, p.z)
                wz = smoothstep(0.185, 0.225, p.z) * smoothstep(0.370, 0.330, p.z)
                y_lim = -0.175 * math.sqrt(max(0.0, 1.0 - min(0.99, abs(p.x) / r_x) ** 2))
                if p.y < y_lim:
                    p.y = p.y * (1.0 - wz) + y_lim * wz
            if abs(p.x) < 0.140 and 0.145 <= p.z <= 0.355 and p.y < -0.135:
                wx = smoothstep(0.140, 0.090, abs(p.x))
                wz = smoothstep(0.145, 0.180, p.z) * smoothstep(0.355, 0.315, p.z)
                t_z = max(0.0, 1.0 - (abs(p.z - 0.22) / 0.14) ** 2)
                target_y = -0.162 - 0.018 * t_z
                if p.y < target_y:
                    p.y = p.y * (1.0 - wx * wz) + target_y * (wx * wz)

        belly_smooth = [
            v for v in bm.verts
            if abs(v.co.x) < 0.145 and 0.145 <= v.co.z <= 0.360 and v.co.y < -0.11
        ]
        if belly_smooth:
            for _ in range(50):
                bmesh.ops.smooth_vert(bm, verts=belly_smooth, factor=0.52, use_axis_x=True, use_axis_y=True, use_axis_z=True)

        for v in bm.verts:
            p = v.co
            if 0.180 <= p.z <= 0.375 and p.y < 0.10:
                wy = smoothstep(0.10, -0.04, p.y)
                wz = smoothstep(0.18, 0.23, p.z) * smoothstep(0.375, 0.33, p.z)
                max_r = 0.168 + 0.040 * max(0.0, (0.33 - p.z) / 0.15)
                target_ax = min(abs(p.x), max_r)
                w = wy * wz
                p.x = math.copysign(abs(p.x) * (1.0 - w) + target_ax * w, p.x)

        mid_torso_smooth = [
            v for v in bm.verts
            if 0.185 <= v.co.z <= 0.365 and v.co.y < 0.10
            and not (v.co.z < 0.180 and v.co.y < -0.05)
        ]
        if mid_torso_smooth:
            for _ in range(35):
                bmesh.ops.smooth_vert(bm, verts=mid_torso_smooth, factor=0.50, use_axis_x=True, use_axis_y=True, use_axis_z=True)

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.to_mesh(body.data)
    bm.free()
    body.data.update()

    hi_body = make_copy(body, "hi_body")
    decimate_and_triangulate(body, target_tris)
    ensure_outward_normals(body)
    print(f"[part] body (continuous head+neck+torso): {tri_count(body)} tris (hi={tri_count(hi_body)})")
    return body, hi_body


def extract_center_back_tail(
    hi_raw,
    target_tris: int = 1800,
    ellipse: tuple[float, float] = (0.215, 0.220),
    z_max: float = 0.215,
    root_target: tuple[float, float, float] = (0.0, 0.165, 0.085),
    floor_clearance: float = 0.004,
):
    """Extracts a standalone watertight tail with an embedded ball-joint root at center lower back."""
    import bmesh
    from mathutils import Vector

    tail = make_copy(hi_raw, "tail")
    bm = bmesh.new()
    bm.from_mesh(tail.data)
    bm.verts.ensure_lookup_table()

    rx, ry = ellipse
    del_verts = [
        v for v in bm.verts
        if v.co.z > z_max or ((v.co.x / rx) ** 2 + ((v.co.y - 0.015) / ry) ** 2 < 1.0)
    ]
    bmesh.ops.delete(bm, geom=del_verts, context="VERTS")
    _keep_largest_component(bm)

    root_vec = Vector(root_target)
    boundary_edges = [e for e in bm.edges if e.is_boundary]
    cap_smooth = []
    if boundary_edges:
        ring = boundary_edges
        for step in (0.35, 0.68, 0.90):
            ext = bmesh.ops.extrude_edge_only(bm, edges=ring)
            new_verts = [g for g in ext["geom"] if isinstance(g, bmesh.types.BMVert)]
            new_edges = [g for g in ext["geom"] if isinstance(g, bmesh.types.BMEdge)]
            ring = [e for e in new_edges if all(v in new_verts for v in e.verts)]
            for v in new_verts:
                v.co = v.co.lerp(root_vec, step * 0.55)
                cap_smooth.append(v)
        if ring:
            center_v = bm.verts.new(root_vec)
            cap_smooth.append(center_v)
            for e in ring:
                try:
                    bm.faces.new((e.verts[0], e.verts[1], center_v))
                except ValueError:
                    pass
        if cap_smooth:
            for _ in range(12):
                bmesh.ops.smooth_vert(bm, verts=cap_smooth, factor=0.50, use_axis_x=True, use_axis_y=True, use_axis_z=True)

    min_z = min(v.co.z for v in bm.verts)
    if min_z < floor_clearance:
        lift = floor_clearance - min_z
        for v in bm.verts:
            if v.co.z < 0.04:
                t = max(0.0, 1.0 - max(0.0, v.co.z - min_z) / 0.04)
                v.co.z += lift * t

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.to_mesh(tail.data)
    bm.free()
    tail.data.update()

    hi_tail = make_copy(tail, "hi_tail")
    decimate_and_triangulate(tail, target_tris)
    ensure_outward_normals(tail)
    print(f"[part] tail: {tri_count(tail)} tris (hi={tri_count(hi_tail)})")
    return tail, hi_tail


def _catmull_rom(pts: list, t: float):
    n = len(pts) - 1
    scaled = max(0.0, min(float(n), t * n))
    i = min(n - 1, int(scaled))
    u = scaled - i
    p0 = pts[max(0, i - 1)]
    p1 = pts[i]
    p2 = pts[min(n, i + 1)]
    p3 = pts[min(n, i + 2)]
    u2 = u * u
    u3 = u2 * u
    return 0.5 * (
        (2.0 * p1)
        + (-p0 + p2) * u
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * u2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * u3
    )


def _lerp_radii(rads: list[tuple[float, float]], t: float) -> tuple[float, float]:
    n = len(rads) - 1
    scaled = max(0.0, min(float(n), t * n))
    i = min(n - 1, int(scaled))
    u = scaled - i
    return (
        rads[i][0] * (1.0 - u) + rads[i + 1][0] * u,
        rads[i][1] * (1.0 - u) + rads[i + 1][1] * u,
    )


def build_swept_arm_pair(
    ctrl_pts: list | None = None,
    ctrl_rads: list[tuple[float, float]] | None = None,
    target_tris: int = 864,
):
    """Builds mirror-symmetric watertight plush arms with embedded shoulder balls."""
    import bmesh
    import bpy
    from mathutils import Vector

    if ctrl_pts is None:
        ctrl_pts = [
            Vector((-0.130, 0.015, 0.315)),
            Vector((-0.175, -0.045, 0.285)),
            Vector((-0.175, -0.130, 0.248)),
            Vector((-0.140, -0.188, 0.242)),
            Vector((-0.105, -0.208, 0.246)),
        ]
    else:
        ctrl_pts = [Vector(p) for p in ctrl_pts]
    if ctrl_rads is None:
        ctrl_rads = [
            (0.058, 0.058),
            (0.055, 0.061),
            (0.051, 0.055),
            (0.047, 0.049),
            (0.039, 0.044),
        ]

    def make_arm(name: str, mirror_x: bool):
        bm = bmesh.new()
        radial = 16
        length_segs = 20
        cap_rings = 4
        rings = []

        def sample_frame(t: float):
            p = _catmull_rom(ctrl_pts, t)
            eps = 0.01
            p_prev = _catmull_rom(ctrl_pts, max(0.0, t - eps))
            p_next = _catmull_rom(ctrl_pts, min(1.0, t + eps))
            tang = (p_next - p_prev).normalized()
            side = tang.cross(Vector((0.0, 0.0, 1.0)))
            if side.length < 1e-4:
                side = Vector((1.0, 0.0, 0.0))
            side.normalize()
            bn = side.cross(tang).normalized()
            return p, tang, side, bn

        p0, t0, s0, b0 = sample_frame(0.0)
        rx0, rz0 = ctrl_rads[0]
        v_start = bm.verts.new(p0 - t0 * rx0 * 0.92)
        for ci in range(1, cap_rings):
            ang_c = (math.pi * 0.5) * (ci / cap_rings)
            sc, cc = math.sin(ang_c), math.cos(ang_c)
            rings.append([
                bm.verts.new(p0 - t0 * (cc * rx0 * 0.92) + s0 * (math.cos(2.0 * math.pi * ri / radial) * rx0 * sc) + b0 * (math.sin(2.0 * math.pi * ri / radial) * rz0 * sc))
                for ri in range(radial)
            ])

        for li in range(length_segs + 1):
            t = li / length_segs
            p, _, side, bn = sample_frame(t)
            rx, rz = _lerp_radii(ctrl_rads, t)
            row = []
            for ri in range(radial):
                th = 2.0 * math.pi * ri / radial
                dimple = 1.0
                if t > 0.86:
                    tip_f = (t - 0.86) / 0.14
                    dimple = 1.0 - 0.055 * tip_f * (max(0.0, math.sin(3.0 * th)) ** 2) * max(0.0, math.cos(th))
                row.append(bm.verts.new(p + side * (math.cos(th) * rx * dimple) + bn * (math.sin(th) * rz * dimple)))
            rings.append(row)

        p1, t1, s1, b1 = sample_frame(1.0)
        rx1, rz1 = ctrl_rads[-1]
        # Walk from the sleeve equator to the paw tip, without folding back.
        for ci in reversed(range(1, cap_rings)):
            ang_c = (math.pi * 0.5) * (ci / cap_rings)
            sc, cc = math.sin(ang_c), math.cos(ang_c)
            rings.append([
                bm.verts.new(p1 + t1 * (cc * rx1 * 0.82) + s1 * (math.cos(2.0 * math.pi * ri / radial) * rx1 * sc) + b1 * (math.sin(2.0 * math.pi * ri / radial) * rz1 * sc))
                for ri in range(radial)
            ])
        v_end = bm.verts.new(p1 + t1 * rx1 * 0.82)

        for ri in range(radial):
            rn = (ri + 1) % radial
            bm.faces.new((v_start, rings[0][rn], rings[0][ri]))
        for idx in range(len(rings) - 1):
            r0, r1 = rings[idx], rings[idx + 1]
            for ri in range(radial):
                rn = (ri + 1) % radial
                bm.faces.new((r0[ri], r0[rn], r1[rn], r1[ri]))
        for ri in range(radial):
            rn = (ri + 1) % radial
            bm.faces.new((rings[-1][ri], rings[-1][rn], v_end))

        if mirror_x:
            for v in bm.verts:
                v.co.x = -v.co.x

        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        me = bpy.data.meshes.new(name)
        bm.to_mesh(me)
        bm.free()
        obj = bpy.data.objects.new(name, me)
        bpy.context.scene.collection.objects.link(obj)
        bpy.ops.object.select_all(action="DESELECT")
        obj.select_set(True)
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.shade_smooth()
        return obj

    arm_l = make_arm("arm_l", mirror_x=False)
    arm_r = make_arm("arm_r", mirror_x=True)
    hi_arm_l = make_copy(arm_l, "hi_arm_l")
    hi_arm_r = make_copy(arm_r, "hi_arm_r")
    for hi_a in (hi_arm_l, hi_arm_r):
        sub = hi_a.modifiers.new("Subsurf", type="SUBSURF")
        sub.levels = 1
        sub.render_levels = 1
        bpy.ops.object.select_all(action="DESELECT")
        hi_a.select_set(True)
        bpy.context.view_layer.objects.active = hi_a
        bpy.ops.object.modifier_apply(modifier=sub.name)

    decimate_and_triangulate(arm_l, target_tris)
    decimate_and_triangulate(arm_r, target_tris)
    ensure_outward_normals(arm_l)
    ensure_outward_normals(arm_r)
    print(f"[part] arm_l: {tri_count(arm_l)} tris, arm_r: {tri_count(arm_r)} tris")
    return arm_l, arm_r, hi_arm_l, hi_arm_r


def raycast_front(obj, x: float, z: float):
    from mathutils import Vector

    ok, loc, nrm, _ = obj.ray_cast(Vector((x, -1.0, z)), Vector((0.0, 1.0, 0.0)))
    if not ok:
        raise RuntimeError(f"Raycast missed on {obj.name} at x={x}, z={z}")
    return loc, nrm


def build_whiskers(body_obj, whisker_defs: list | None = None) -> list:
    """Builds raycast-seated curved tapered 3D ivory whiskers rigidly parented to head."""
    import bmesh
    import bpy
    from mathutils import Vector

    if whisker_defs is None:
        whisker_defs = [
            (-1.0, 0.068, 0.508, -0.005, 0.076,  0.008),
            (-1.0, 0.072, 0.498, -0.004, 0.086, -0.005),
            (-1.0, 0.066, 0.488, -0.002, 0.072, -0.019),
            ( 1.0, 0.068, 0.508, -0.005, 0.076,  0.008),
            ( 1.0, 0.072, 0.498, -0.004, 0.086, -0.005),
            ( 1.0, 0.066, 0.488, -0.002, 0.072, -0.019),
        ]
    objs = []
    for idx, (side, wx, wz, dy_out, dx_len, dz_drop) in enumerate(whisker_defs):
        whit, _ = raycast_front(body_obj, side * wx, wz)
        bm = bmesh.new()
        segs = 6
        rings = []
        for i in range(segs + 1):
            t = i / segs
            p = Vector((
                whit.x + side * dx_len * t,
                whit.y - 0.004 + dy_out * t + 0.022 * (t * t),
                whit.z + dz_drop * t - 0.005 * (t * t),
            ))
            r = 0.0020 * (1.0 - 0.75 * t)
            rings.append([
                bm.verts.new(p + Vector((0.0, math.cos(2.0 * math.pi * k / 4.0) * r, math.sin(2.0 * math.pi * k / 4.0) * r)))
                for k in range(4)
            ])
        for i in range(segs):
            r0, r1 = rings[i], rings[i + 1]
            for k in range(4):
                kn = (k + 1) % 4
                bm.faces.new((r0[k], r0[kn], r1[kn], r1[k]))
        bm.faces.new(rings[-1])
        bmesh.ops.triangulate(bm, faces=bm.faces[:])
        wme = bpy.data.meshes.new(f"whisker_{idx}")
        bm.to_mesh(wme)
        bm.free()
        wobj = bpy.data.objects.new(f"whisker_{idx}", wme)
        bpy.context.scene.collection.objects.link(wobj)
        bpy.context.view_layer.objects.active = wobj
        bpy.ops.object.shade_smooth()
        objs.append(wobj)
    return objs


def detect_eye_and_nose_centers(body_obj, bc_arr, face_xz=None):
    """Detects symmetric eye/nose centroids + 5x5 geometric raycast true_front_y."""
    import numpy as np
    from mathutils import Vector

    h, w, _ = bc_arr.shape
    uv_layer = body_obj.data.uv_layers.active.data
    left_pts, right_pts, nose_pts = [], [], []
    for poly in body_obj.data.polygons:
        for li in poly.loop_indices:
            v = body_obj.data.vertices[body_obj.data.loops[li].vertex_index].co
            if v.y > -0.17:
                continue
            u, vv = uv_layer[li].uv
            ix = min(w - 1, max(0, int(u * w)))
            iy = min(h - 1, max(0, int(vv * h)))
            r, g, b = bc_arr[iy, ix, 0], bc_arr[iy, ix, 1], bc_arr[iy, ix, 2]
            if 0.299 * r + 0.587 * g + 0.114 * b < 0.16:
                if 0.51 < v.z < 0.65:
                    if v.x < -0.05:
                        left_pts.append((v.x, v.y, v.z))
                    elif v.x > 0.05:
                        right_pts.append((v.x, v.y, v.z))
                if abs(v.x) < 0.045 and 0.48 < v.z < 0.56:
                    nose_pts.append((v.x, v.y, v.z))

    def centroid(pts, fallback):
        if not pts:
            return Vector(fallback)
        arr = np.array(pts, dtype=np.float32)
        return Vector((float(arr[:, 0].mean()), float(arr[:, 1].mean()), float(arr[:, 2].mean())))

    def raycast_front_y(eye_c: Vector) -> float:
        hits = []
        for dx in (-0.02, -0.01, 0.0, 0.01, 0.02):
            for dz in (-0.02, -0.01, 0.0, 0.01, 0.02):
                ok, loc, _, _ = body_obj.ray_cast(Vector((eye_c.x + dx, -1.0, eye_c.z + dz)), Vector((0.0, 1.0, 0.0)))
                if ok:
                    hits.append(float(loc.y))
        return min(hits) if hits else -0.236

    el = centroid(left_pts, (-0.115, -0.220, 0.576))
    er = centroid(right_pts, (0.115, -0.220, 0.576))
    ns = centroid(nose_pts, (0.0, -0.262, 0.530))
    if face_xz is not None:
        # A dark mask can bias the pixel centroid well outside the eyeball.
        for point, (x, z) in zip((el, er, ns), face_xz, strict=True):
            point.x, point.z = x, z
            point.y = raycast_front_y(point)
    el_front_y = raycast_front_y(el)
    er_front_y = raycast_front_y(er)
    print(
        f"[eyes] auto-detected eye_l={tuple(round(c, 3) for c in el)} true_front_y={el_front_y:.3f} ({len(left_pts)} pts), "
        f"eye_r={tuple(round(c, 3) for c in er)} true_front_y={er_front_y:.3f} ({len(right_pts)} pts), "
        f"nose={tuple(round(c, 3) for c in ns)} ({len(nose_pts)} pts)"
    )
    return el, er, ns, el_front_y, er_front_y


def build_eyelid_shell(
    name: str,
    pivot,
    radius: float = 0.056,
    width_scale: float = 1.18,
    alpha_min: float = 1.28,
    alpha_max: float = 3.35,
    theta_max: float = 1.15,
):
    """Builds a singularity-free spherical-band eyelid shell swept around +X (zero bowtie!)."""
    import bmesh
    import bpy
    from mathutils import Vector

    bm = bmesh.new()
    u_segs, v_segs = 12, 10
    verts_grid = []
    for iv in range(v_segs + 1):
        alpha = alpha_min + (alpha_max - alpha_min) * (iv / v_segs)
        row = []
        for iu in range(u_segs + 1):
            x_ang = -theta_max + 2.0 * theta_max * (iu / u_segs)
            cx_r = math.cos(x_ang)
            lx = math.sin(x_ang) * radius * width_scale
            ly = -math.cos(alpha) * cx_r * radius
            lz = math.sin(alpha) * cx_r * radius
            row.append(bm.verts.new(pivot + Vector((lx, ly, lz))))
        verts_grid.append(row)
    for iv in range(v_segs):
        for iu in range(u_segs):
            f = bm.faces.new((
                verts_grid[iv][iu],
                verts_grid[iv][iu + 1],
                verts_grid[iv + 1][iu + 1],
                verts_grid[iv + 1][iu],
            ))
            f.normal_update()
            if f.normal.dot(f.calc_center_median() - pivot) < 0.0:
                f.normal_flip()
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    obj = bpy.data.objects.new(name, me)
    bpy.context.scene.collection.objects.link(obj)
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.shade_smooth()
    return obj


# ---------------------------------------------------------------------------
# 3. 3-View Projection & Shared 1024x1024 PBR Atlas Baking
# ---------------------------------------------------------------------------

def sample_image_region_linear(img_path: str, x0: int, x1: int, y0: int, y1: int):
    import bpy
    import numpy as np

    im = bpy.data.images.load(img_path, check_existing=True)
    w, h = im.size[0], im.size[1]
    px = np.array(im.pixels[:], dtype=np.float32).reshape((h, w, 4))
    by0 = max(0, h - y1)
    by1 = min(h, h - y0)
    med = np.median(px[by0:by1, x0:x1, :3].reshape(-1, 3), axis=0)
    return (
        float(srgb_to_linear(float(med[0]))),
        float(srgb_to_linear(float(med[1]))),
        float(srgb_to_linear(float(med[2]))),
        1.0,
    )


def sample_forehead_rgb(body_obj, bc_arr):
    import numpy as np

    h, w, _ = bc_arr.shape
    uv_layer = body_obj.data.uv_layers.active.data
    samples = []
    for poly in body_obj.data.polygons:
        for li in poly.loop_indices:
            v = body_obj.data.vertices[body_obj.data.loops[li].vertex_index].co
            if abs(v.x) < 0.08 and 0.64 <= v.z <= 0.72 and v.y < -0.15:
                u, vv = uv_layer[li].uv
                ix = min(w - 1, max(0, int(u * w)))
                iy = min(h - 1, max(0, int(vv * h)))
                samples.append(bc_arr[iy, ix, :3])
    if not samples:
        return [0.60, 0.48, 0.36, 1.0]
    med = np.median(np.array(samples, dtype=np.float32), axis=0)
    rgb = [float(med[0]), float(med[1]), float(med[2]), 1.0]
    print(f"[uv] sampled forehead eyelid RGB={tuple(round(c, 3) for c in rgb[:3])} ({len(samples)} pts)")
    return rgb


def _make_projection_node(nt, img, axis_u_out, axis_v_out, from_u, from_v, ax_px, ay_px, img_size: float = 1024.0):
    map_u = nt.nodes.new("ShaderNodeMapRange")
    map_u.clamp = False  # asymmetric tail extrapolates cleanly into edge-bled pixels!
    map_u.inputs["From Min"].default_value = from_u[0]
    map_u.inputs["From Max"].default_value = from_u[1]
    map_u.inputs["To Min"].default_value = ax_px[0] / img_size
    map_u.inputs["To Max"].default_value = ax_px[1] / img_size
    nt.links.new(axis_u_out, map_u.inputs["Value"])

    map_v = nt.nodes.new("ShaderNodeMapRange")
    map_v.clamp = True
    map_v.inputs["From Min"].default_value = from_v[0]
    map_v.inputs["From Max"].default_value = from_v[1]
    map_v.inputs["To Min"].default_value = 1.0 - (ay_px[1] / img_size)
    map_v.inputs["To Max"].default_value = 1.0 - (ay_px[0] / img_size)
    nt.links.new(axis_v_out, map_v.inputs["Value"])

    comb = nt.nodes.new("ShaderNodeCombineXYZ")
    nt.links.new(map_u.outputs["Result"], comb.inputs["X"])
    nt.links.new(map_v.outputs["Result"], comb.inputs["Y"])

    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = img
    tex.extension = "EXTEND"
    nt.links.new(comb.outputs["Vector"], tex.inputs["Vector"])
    return tex


def _make_fur_noise_color(nt, pos_out, base_rgba, scale: float = 125.0, strength: float = 0.65):
    nf = nt.nodes.new("ShaderNodeTexNoise")
    nf.inputs["Scale"].default_value = scale
    nf.inputs["Detail"].default_value = 8.0
    nf.inputs["Roughness"].default_value = 0.72
    nt.links.new(pos_out, nf.inputs["Vector"])

    ramp = nt.nodes.new("ShaderNodeMapRange")
    ramp.clamp = True
    ramp.inputs["From Min"].default_value = 0.25
    ramp.inputs["From Max"].default_value = 0.75
    ramp.inputs["To Min"].default_value = 0.91
    ramp.inputs["To Max"].default_value = 1.07
    nt.links.new(nf.outputs["Fac"], ramp.inputs["Value"])

    mix = nt.nodes.new("ShaderNodeMix")
    mix.data_type = "RGBA"
    mix.blend_type = "MULTIPLY"
    mix.inputs["Factor"].default_value = strength
    mix.inputs["A"].default_value = base_rgba
    nt.links.new(ramp.outputs["Result"], mix.inputs["B"])
    return mix.outputs["Result"]


def make_3view_source_material(name: str, kind: str, bbox, imgs, palette, bounds_px: dict):
    """Builds a normal-weighted 3-view bake-source shader for body, arm, prop, or tail."""
    import bpy

    front_img, side_img, back_img = imgs
    fur_rgba, cream_rgba, prop_rgba = palette
    min_x, max_x, min_y, max_y, min_z, max_z = bbox

    front_ax = tuple(bounds_px["front"]["head_x"])
    front_ay = tuple(bounds_px["front"]["proj_ay"])
    side_ax = tuple(bounds_px["side_left"]["head_x"])
    side_ay = tuple(bounds_px["side_left"]["proj_ay"])
    back_ax = tuple(bounds_px["back"]["head_x"])
    back_ay = tuple(bounds_px["back"]["proj_ay"])

    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    geom = nt.nodes.new("ShaderNodeNewGeometry")
    sep_p = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep_n = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geom.outputs["Position"], sep_p.inputs["Vector"])
    nt.links.new(geom.outputs["Normal"], sep_n.inputs["Vector"])

    t_front = _make_projection_node(nt, front_img, sep_p.outputs["X"], sep_p.outputs["Z"], (min_x, max_x), (min_z, max_z), front_ax, front_ay)
    t_back = _make_projection_node(nt, back_img, sep_p.outputs["X"], sep_p.outputs["Z"], (max_x, min_x), (min_z, max_z), back_ax, back_ay)
    t_side = _make_projection_node(nt, side_img, sep_p.outputs["Y"], sep_p.outputs["Z"], (min_y, max_y), (min_z, max_z), side_ax, side_ay)

    w_front = nt.nodes.new("ShaderNodeMapRange")
    w_front.clamp = True
    w_front.inputs["From Min"].default_value = -0.05
    w_front.inputs["From Max"].default_value = -0.65
    nt.links.new(sep_n.outputs["Y"], w_front.inputs["Value"])

    w_back = nt.nodes.new("ShaderNodeMapRange")
    w_back.clamp = True
    w_back.inputs["From Min"].default_value = 0.05
    w_back.inputs["From Max"].default_value = 0.65
    nt.links.new(sep_n.outputs["Y"], w_back.inputs["Value"])

    abs_nx = nt.nodes.new("ShaderNodeMath")
    abs_nx.operation = "ABSOLUTE"
    nt.links.new(sep_n.outputs["X"], abs_nx.inputs[0])

    w_side = nt.nodes.new("ShaderNodeMapRange")
    w_side.clamp = True
    w_side.inputs["From Min"].default_value = 0.25
    w_side.inputs["From Max"].default_value = 0.78
    nt.links.new(abs_nx.outputs["Value"], w_side.inputs["Value"])

    fur_col = _make_fur_noise_color(nt, geom.outputs["Position"], fur_rgba)
    cream_col = _make_fur_noise_color(nt, geom.outputs["Position"], cream_rgba, scale=135.0, strength=0.55)

    m_side = nt.nodes.new("ShaderNodeMix")
    m_side.data_type = "RGBA"
    nt.links.new(w_side.outputs["Result"], m_side.inputs["Factor"])
    nt.links.new(fur_col, m_side.inputs["A"])
    nt.links.new(t_side.outputs["Color"], m_side.inputs["B"])

    m_back = nt.nodes.new("ShaderNodeMix")
    m_back.data_type = "RGBA"
    nt.links.new(w_back.outputs["Result"], m_back.inputs["Factor"])
    nt.links.new(m_side.outputs["Result"], m_back.inputs["A"])
    nt.links.new(t_back.outputs["Color"], m_back.inputs["B"])

    m_front = nt.nodes.new("ShaderNodeMix")
    m_front.data_type = "RGBA"
    nt.links.new(w_front.outputs["Result"], m_front.inputs["Factor"])
    nt.links.new(m_back.outputs["Result"], m_front.inputs["A"])
    nt.links.new(t_front.outputs["Color"], m_front.inputs["B"])
    tri_col = m_front.outputs["Result"]

    if kind == "body":
        abs_x = nt.nodes.new("ShaderNodeMath")
        abs_x.operation = "ABSOLUTE"
        nt.links.new(sep_p.outputs["X"], abs_x.inputs[0])

        bx = nt.nodes.new("ShaderNodeMapRange")
        bx.clamp = True
        bx.inputs["From Min"].default_value = 0.135
        bx.inputs["From Max"].default_value = 0.095
        nt.links.new(abs_x.outputs["Value"], bx.inputs["Value"])

        bz_low = nt.nodes.new("ShaderNodeMapRange")
        bz_low.clamp = True
        bz_low.inputs["From Min"].default_value = 0.135
        bz_low.inputs["From Max"].default_value = 0.165
        nt.links.new(sep_p.outputs["Z"], bz_low.inputs["Value"])

        bz_high = nt.nodes.new("ShaderNodeMapRange")
        bz_high.clamp = True
        bz_high.inputs["From Min"].default_value = 0.395
        bz_high.inputs["From Max"].default_value = 0.365
        nt.links.new(sep_p.outputs["Z"], bz_high.inputs["Value"])

        by = nt.nodes.new("ShaderNodeMapRange")
        by.clamp = True
        by.inputs["From Min"].default_value = -0.01
        by.inputs["From Max"].default_value = -0.06
        nt.links.new(sep_p.outputs["Y"], by.inputs["Value"])

        b1 = nt.nodes.new("ShaderNodeMath")
        b1.operation = "MULTIPLY"
        nt.links.new(bx.outputs["Result"], b1.inputs[0])
        nt.links.new(bz_low.outputs["Result"], b1.inputs[1])
        b2 = nt.nodes.new("ShaderNodeMath")
        b2.operation = "MULTIPLY"
        nt.links.new(b1.outputs["Value"], b2.inputs[0])
        nt.links.new(bz_high.outputs["Result"], b2.inputs[1])
        belly_mask = nt.nodes.new("ShaderNodeMath")
        belly_mask.operation = "MULTIPLY"
        nt.links.new(b2.outputs["Value"], belly_mask.inputs[0])
        nt.links.new(by.outputs["Result"], belly_mask.inputs[1])

        fx = nt.nodes.new("ShaderNodeMapRange")
        fx.clamp = True
        fx.inputs["From Min"].default_value = 0.080
        fx.inputs["From Max"].default_value = 0.118
        nt.links.new(abs_x.outputs["Value"], fx.inputs["Value"])

        fz = nt.nodes.new("ShaderNodeMapRange")
        fz.clamp = True
        fz.inputs["From Min"].default_value = 0.175
        fz.inputs["From Max"].default_value = 0.210
        nt.links.new(sep_p.outputs["Z"], fz.inputs["Value"])

        fy = nt.nodes.new("ShaderNodeMapRange")
        fy.clamp = True
        fy.inputs["From Min"].default_value = 0.08
        fy.inputs["From Max"].default_value = 0.02
        nt.links.new(sep_p.outputs["Y"], fy.inputs["Value"])

        f1 = nt.nodes.new("ShaderNodeMath")
        f1.operation = "MULTIPLY"
        nt.links.new(fx.outputs["Result"], f1.inputs[0])
        nt.links.new(fz.outputs["Result"], f1.inputs[1])
        flank_mask = nt.nodes.new("ShaderNodeMath")
        flank_mask.operation = "MULTIPLY"
        nt.links.new(f1.outputs["Value"], flank_mask.inputs[0])
        nt.links.new(fy.outputs["Result"], flank_mask.inputs[1])

        m_flank = nt.nodes.new("ShaderNodeMix")
        m_flank.data_type = "RGBA"
        nt.links.new(flank_mask.outputs["Value"], m_flank.inputs["Factor"])
        nt.links.new(tri_col, m_flank.inputs["A"])
        nt.links.new(fur_col, m_flank.inputs["B"])

        m_belly = nt.nodes.new("ShaderNodeMix")
        m_belly.data_type = "RGBA"
        nt.links.new(belly_mask.outputs["Value"], m_belly.inputs["Factor"])
        nt.links.new(m_flank.outputs["Result"], m_belly.inputs["A"])
        nt.links.new(cream_col, m_belly.inputs["B"])

        z_head = nt.nodes.new("ShaderNodeMapRange")
        z_head.clamp = True
        z_head.inputs["From Min"].default_value = 0.372
        z_head.inputs["From Max"].default_value = 0.398
        nt.links.new(sep_p.outputs["Z"], z_head.inputs["Value"])

        m_final = nt.nodes.new("ShaderNodeMix")
        m_final.data_type = "RGBA"
        nt.links.new(z_head.outputs["Result"], m_final.inputs["Factor"])
        nt.links.new(m_belly.outputs["Result"], m_final.inputs["A"])
        nt.links.new(tri_col, m_final.inputs["B"])
        nt.links.new(m_final.outputs["Result"], emit.inputs["Color"])
    elif kind == "arm":
        nt.links.new(fur_col, emit.inputs["Color"])
    elif kind == "prop":
        nf = nt.nodes.new("ShaderNodeMapRange")
        nf.clamp = True
        nf.inputs["From Min"].default_value = -0.10
        nf.inputs["From Max"].default_value = -0.55
        nt.links.new(sep_n.outputs["Y"], nf.inputs["Value"])

        m_s = nt.nodes.new("ShaderNodeMix")
        m_s.data_type = "RGBA"
        nt.links.new(nf.outputs["Result"], m_s.inputs["Factor"])
        m_s.inputs["A"].default_value = prop_rgba
        nt.links.new(t_front.outputs["Color"], m_s.inputs["B"])
        nt.links.new(m_s.outputs["Result"], emit.inputs["Color"])
    elif kind == "tail":
        yr = nt.nodes.new("ShaderNodeMapRange")
        yr.clamp = True
        yr.inputs["From Min"].default_value = 0.22
        yr.inputs["From Max"].default_value = 0.19
        nt.links.new(sep_p.outputs["Y"], yr.inputs["Value"])

        m_t = nt.nodes.new("ShaderNodeMix")
        m_t.data_type = "RGBA"
        nt.links.new(yr.outputs["Result"], m_t.inputs["Factor"])
        nt.links.new(tri_col, m_t.inputs["A"])
        nt.links.new(fur_col, m_t.inputs["B"])
        nt.links.new(m_t.outputs["Result"], emit.inputs["Color"])
    else:
        raise ValueError(f"Unknown source material kind: {kind!r}")
    return mat


def make_bake_image(name: str, is_color: bool = True, res: int = 1024):
    import bpy

    img = bpy.data.images.new(name=name, width=res, height=res, alpha=False)
    img.colorspace_settings.name = "sRGB" if is_color else "Non-Color"
    return img


def setup_cycles(samples: int = 24) -> None:
    import bpy

    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = False
    scene.cycles.use_adaptive_sampling = False
    scene.render.bake.margin = 10
    scene.render.bake.margin_type = "EXTEND"


def set_bake_target_all_mats(obj, img) -> None:
    for slot in obj.material_slots:
        mat = slot.material
        if not mat or not mat.use_nodes:
            continue
        nt = mat.node_tree
        for n in list(nt.nodes):
            if n.name == "__bake_target__":
                nt.nodes.remove(n)
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.name = "__bake_target__"
        tex.image = img
        for n in nt.nodes:
            n.select = False
        tex.select = True
        nt.nodes.active = tex


def find_empty_blocks(bc_arr, count: int = 2, size: int = 16) -> list[tuple[int, int]]:
    h, w, _ = bc_arr.shape
    found = []
    for y in range(4, h - size - 4, size):
        for x in range(4, w - size - 4, size):
            if float(bc_arr[y:y + size, x:x + size, :3].max()) < 0.001:
                found.append((x, y))
                if len(found) >= count:
                    return found
    while len(found) < count:
        found.append((w - size - 4 - len(found) * size, 4))
    return found


def bake_shared_pbr_atlas(
    textured_parts: list,
    hi_parts: list,
    src_mats: dict,
    body_obj,
    out_dir: str,
    prop_mat_name: str = "MatSrc_Prop",
    tex_res: int = 1024,
    ao_floor: float = 0.56,
    samples: int = 24,
    whisker_rgba: tuple[float, float, float, float] = (0.95, 0.90, 0.82, 1.0),
    face_xz=None,
    lid_color=None,
):
    """Bakes shared 1024x1024 base_color, normal, and ORM (R=AO, G=Rough, B=Sheen) atlas."""
    import bpy
    import numpy as np

    os.makedirs(out_dir, exist_ok=True)
    low_dups = []
    for p in textured_parts:
        d = make_copy(p, f"__bake_{p.name}")
        d.data.materials.clear()
        d.data.materials.append(src_mats[p.name])
        low_dups.append(d)

    bpy.ops.object.select_all(action="DESELECT")
    for d in low_dups:
        d.select_set(True)
    bpy.context.view_layer.objects.active = low_dups[0]
    bpy.ops.object.join()
    bake_low = low_dups[0]
    bake_low.name = "__bake_low"

    prop_mat_idx = next(
        (i for i, s in enumerate(bake_low.material_slots) if s.material and s.material.name == prop_mat_name),
        -1,
    )

    bpy.ops.object.select_all(action="DESELECT")
    # Keep each high/low pair isolated for normal rays at contact seams.
    for index, hp in enumerate(hi_parts):
        hp.location.x += 2.0 * index
        hp.select_set(True)
    bpy.context.view_layer.objects.active = hi_parts[0]
    bpy.ops.object.join()
    bake_hi = hi_parts[0]
    bake_hi.name = "__bake_hi"

    setup_cycles(samples=samples)
    if tex_res not in (1024, 2048):
        raise ValueError("Use 1024 or 2048 (2x supersampling)")
    bpy.context.scene.render.bake.margin = 10 * (tex_res // 1024)
    # Only the duplicate assembly should cast shadows during AO.
    for obj in textured_parts:
        obj.hide_render = True

    bc_img = make_bake_image("pal_base_color", is_color=True, res=tex_res)
    set_bake_target_all_mats(bake_low, bc_img)
    bpy.ops.object.select_all(action="DESELECT")
    bake_low.select_set(True)
    bpy.context.view_layer.objects.active = bake_low
    bpy.ops.object.bake(type="EMIT", use_selected_to_active=False)

    verts = bake_low.data.vertices
    rest = np.empty((len(verts), 3), dtype=np.float32)
    verts.foreach_get("co", rest.ravel())
    separated = rest.copy()
    offsets = {src_mats[p.name].name: 2.0 * i for i, p in enumerate(textured_parts)}
    for face in bake_low.data.polygons:
        material = bake_low.material_slots[face.material_index].material
        indices = list(face.vertices)
        separated[indices, 0] = rest[indices, 0] + offsets[material.name]
    verts.foreach_set("co", separated.ravel())
    bake_low.data.update()
    norm_img = make_bake_image("pal_normal", is_color=False, res=tex_res)
    set_bake_target_all_mats(bake_low, norm_img)
    bpy.ops.object.select_all(action="DESELECT")
    bake_hi.select_set(True)
    bake_low.select_set(True)
    bpy.context.view_layer.objects.active = bake_low
    bpy.ops.object.bake(type="NORMAL", normal_space="TANGENT", use_selected_to_active=True, cage_extrusion=0.008, max_ray_distance=0.035)
    norm_path = os.path.join(out_dir, "normal.png")
    norm_img.filepath_raw = norm_path
    norm_img.file_format = "PNG"
    norm_img.save()

    verts.foreach_set("co", rest.ravel())
    bake_low.data.update()
    bake_hi.hide_render = True
    bake_hi.hide_viewport = True
    ao_img = make_bake_image("pal_ao_temp", is_color=False, res=tex_res)
    set_bake_target_all_mats(bake_low, ao_img)
    bpy.ops.object.select_all(action="DESELECT")
    bake_low.select_set(True)
    bpy.context.view_layer.objects.active = bake_low
    bpy.ops.object.bake(type="AO", use_selected_to_active=False)

    bc_arr = np.array(bc_img.pixels[:], dtype=np.float32).reshape((tex_res, tex_res, 4))
    for obj in textured_parts:
        obj.hide_render = False
    eye_l, eye_r, nose, el_front_y, er_front_y = detect_eye_and_nose_centers(body_obj, bc_arr, face_xz)
    eyelid_rgba = lid_color if lid_color is not None else sample_forehead_rgb(body_obj, bc_arr)

    me = bake_low.data
    col_attr = me.color_attributes.get("rs_mask")
    if col_attr:
        me.color_attributes.remove(col_attr)
    col_attr = me.color_attributes.new(name="rs_mask", type="FLOAT_COLOR", domain="CORNER")
    for poly in me.polygons:
        is_prop = (poly.material_index == prop_mat_idx)
        for li in poly.loop_indices:
            v = me.vertices[me.loops[li].vertex_index].co
            if is_prop:
                rough, sheen = 0.66, 0.0
            else:
                rough, sheen = 0.92, 1.0
                if v.y < -0.14:
                    de = min((v - eye_l).length, (v - eye_r).length)
                    if de < 0.040:
                        rough, sheen = 0.04, 0.0
                    elif de < 0.046:
                        t = (de - 0.040) / 0.006
                        rough = 0.04 * (1.0 - t) + 0.92 * t
                        sheen = t
                    dn = (v - nose).length
                    if dn < 0.026:
                        rough = min(rough, 0.14)
                        sheen = 0.0
                    elif dn < 0.032:
                        t = (dn - 0.026) / 0.006
                        rough = min(rough, 0.14 * (1.0 - t) + 0.92 * t)
                        sheen = min(sheen, t)
            col_attr.data[li].color = (0.0, rough, sheen, 1.0)

    rs_mat = bpy.data.materials.new("__PalSpatialRS")
    rs_mat.use_nodes = True
    nt = rs_mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    attr_node = nt.nodes.new("ShaderNodeAttribute")
    attr_node.attribute_name = "rs_mask"
    nt.links.new(attr_node.outputs["Color"], emit.inputs["Color"])
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])
    for s in bake_low.material_slots:
        s.material = rs_mat

    rs_img = make_bake_image("pal_rs_temp", is_color=False, res=tex_res)
    set_bake_target_all_mats(bake_low, rs_img)
    bpy.ops.object.select_all(action="DESELECT")
    bake_low.select_set(True)
    bpy.context.view_layer.objects.active = bake_low
    bpy.ops.object.bake(type="EMIT", use_selected_to_active=False)

    ao_px = np.array(ao_img.pixels[:], dtype=np.float32).reshape((tex_res, tex_res, 4))[:, :, 0]
    rs_px = np.array(rs_img.pixels[:], dtype=np.float32).reshape((tex_res, tex_res, 4))
    ao_soft = np.clip(ao_floor + (1.0 - ao_floor) * ao_px, ao_floor, 1.0)
    orm_arr = np.ones((tex_res, tex_res, 4), dtype=np.float32)
    orm_arr[:, :, 0] = ao_soft
    orm_arr[:, :, 1] = np.clip(rs_px[:, :, 1], 0.04, 0.96)
    orm_arr[:, :, 2] = np.clip(rs_px[:, :, 2], 0.0, 1.0)

    blocks = find_empty_blocks(bc_arr, count=2, size=16)
    wx0, wy0 = blocks[0]
    lx0, ly0 = blocks[1]
    bc_arr[wy0:wy0 + 16, wx0:wx0 + 16, :] = list(whisker_rgba)
    orm_arr[wy0:wy0 + 16, wx0:wx0 + 16, :] = [1.0, 0.58, 0.0, 1.0]
    w_uv = ((wx0 + 8.0) / tex_res, (wy0 + 8.0) / tex_res)

    bc_arr[ly0:ly0 + 16, lx0:lx0 + 16, :] = eyelid_rgba
    orm_arr[ly0:ly0 + 16, lx0:lx0 + 16, :] = [0.96, 0.92, 1.0, 1.0]
    l_uv = ((lx0 + 8.0) / tex_res, (ly0 + 8.0) / tex_res)

    bc_path = os.path.join(out_dir, "base_color.png")
    bc_img.pixels.foreach_set(bc_arr.ravel())
    bc_img.filepath_raw = bc_path
    bc_img.file_format = "PNG"
    bc_img.save()

    orm_path = os.path.join(out_dir, "orm.png")
    orm_img = make_bake_image("pal_orm", is_color=False, res=tex_res)
    orm_img.pixels.foreach_set(orm_arr.ravel())
    orm_img.filepath_raw = orm_path
    orm_img.file_format = "PNG"
    orm_img.save()

    if tex_res == 2048:
        # Filter albedo in linear light and renormalize tangent-space normals.
        for img in (bc_img, norm_img, orm_img):
            pixels = np.empty(tex_res * tex_res * 4, dtype=np.float32)
            img.pixels.foreach_get(pixels)
            rgb = pixels.reshape(tex_res, tex_res, 4)[:, :, :3]
            if img == bc_img:
                rgb[:] = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
            small = pixels.reshape(1024, 2, 1024, 2, 4).mean(axis=(1, 3))
            rgb = small[:, :, :3]
            if img == bc_img:
                rgb[:] = np.where(rgb <= 0.0031308, rgb * 12.92, 1.055 * rgb ** (1 / 2.4) - 0.055)
            elif img == norm_img:
                n = rgb * 2 - 1
                rgb[:] = 0.5 + 0.5 * n / np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-6)
            img.scale(1024, 1024)
            img.pixels.foreach_set(small.ravel())
            img.save()

    bpy.data.objects.remove(bake_low, do_unlink=True)
    bpy.data.objects.remove(bake_hi, do_unlink=True)
    bpy.data.materials.remove(rs_mat)
    bpy.data.images.remove(rs_img)
    return bc_path, norm_path, orm_path, eye_l, eye_r, nose, el_front_y, er_front_y, w_uv, l_uv


def apply_plush_material(mat_name: str, base_path: str, norm_path: str, orm_path: str):
    import bpy

    mat = bpy.data.materials.new(mat_name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    base_tex = nt.nodes.new("ShaderNodeTexImage")
    base_tex.image = bpy.data.images.load(base_path)
    base_tex.image.colorspace_settings.name = "sRGB"
    nt.links.new(base_tex.outputs["Color"], bsdf.inputs["Base Color"])

    norm_tex = nt.nodes.new("ShaderNodeTexImage")
    norm_tex.image = bpy.data.images.load(norm_path)
    norm_tex.image.colorspace_settings.name = "Non-Color"
    norm_map = nt.nodes.new("ShaderNodeNormalMap")
    norm_map.inputs["Strength"].default_value = 1.0
    nt.links.new(norm_tex.outputs["Color"], norm_map.inputs["Color"])
    nt.links.new(norm_map.outputs["Normal"], bsdf.inputs["Normal"])

    orm_tex = nt.nodes.new("ShaderNodeTexImage")
    orm_tex.image = bpy.data.images.load(orm_path)
    orm_tex.image.colorspace_settings.name = "Non-Color"
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    sep.name = "orm_sep_node"
    nt.links.new(orm_tex.outputs["Color"], sep.inputs["Color"])
    nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])
    bsdf.inputs["Metallic"].default_value = 0.0
    return mat
