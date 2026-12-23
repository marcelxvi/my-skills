"""Option-C Ultra-Plush procedural shader builder, unified UV atlas packer, and Cycles PBR baker."""
from __future__ import annotations

import os
import bpy
import numpy as np


def _ensure_cycles_engine():
    scene = bpy.context.scene
    try:
        scene.render.engine = "CYCLES"
    except TypeError as err:
        raise RuntimeError(f"Could not enable CYCLES engine: {err}") from err
    scene.cycles.device = "CPU"
    scene.cycles.use_denoising = False
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.03


def _new_material(name: str):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (900, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (600, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    return mat, nt, bsdf, out


def _rgba(rgb, a=1.0):
    return (float(rgb[0]), float(rgb[1]), float(rgb[2]), float(a))


def _set_input(node, name: str, val):
    if name in node.inputs:
        node.inputs[name].default_value = val


def _mix_rgba(nt, fac, col_a, col_b, loc=(0, 0)):
    node = nt.nodes.new("ShaderNodeMix")
    node.data_type = "RGBA"
    node.location = loc
    node.clamp_factor = True
    if isinstance(fac, (int, float)):
        node.inputs["Factor"].default_value = float(fac)
    else:
        nt.links.new(fac, node.inputs["Factor"])
    if isinstance(col_a, (tuple, list)):
        node.inputs["A"].default_value = col_a
    else:
        nt.links.new(col_a, node.inputs["A"])
    if isinstance(col_b, (tuple, list)):
        node.inputs["B"].default_value = col_b
    else:
        nt.links.new(col_b, node.inputs["B"])
    return node.outputs["Result"]


def _ellipsoid_mask(nt, vec_out, center, radii, inner=0.55, outer=1.05, loc=(0, 0)):
    """Soft smoothstep mask in Blender Object space (Z-up, -Y forward)."""
    sub = nt.nodes.new("ShaderNodeVectorMath")
    sub.operation = "SUBTRACT"
    sub.location = (loc[0], loc[1])
    nt.links.new(vec_out, sub.inputs[0])
    sub.inputs[1].default_value = center

    div = nt.nodes.new("ShaderNodeVectorMath")
    div.operation = "DIVIDE"
    div.location = (loc[0] + 160, loc[1])
    nt.links.new(sub.outputs["Vector"], div.inputs[0])
    div.inputs[1].default_value = radii

    dist = nt.nodes.new("ShaderNodeVectorMath")
    dist.operation = "LENGTH"
    dist.location = (loc[0] + 320, loc[1])
    nt.links.new(div.outputs["Vector"], dist.inputs[0])

    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.location = (loc[0] + 480, loc[1])
    mr.interpolation_type = "SMOOTHSTEP"
    mr.clamp = True
    mr.inputs["From Min"].default_value = inner
    mr.inputs["From Max"].default_value = outer
    mr.inputs["To Min"].default_value = 1.0
    mr.inputs["To Max"].default_value = 0.0
    nt.links.new(dist.outputs["Value"], mr.inputs["Value"])
    return mr.outputs["Result"]


def _build_body_plush_material(spec: dict):
    pal = spec["palette"]
    mat, nt, bsdf, out = _new_material("src_body_plush")
    mat["altpet_sheen"] = 1.0

    tc = nt.nodes.new("ShaderNodeTexCoord")
    tc.location = (-1600, 0)
    obj_vec = tc.outputs["Object"]

    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    sep.location = (-1380, 260)
    nt.links.new(obj_vec, sep.inputs["Vector"])

    # Soft multi-scale plush fiber noise for organic feathering & tonal depth
    noise_macro = nt.nodes.new("ShaderNodeTexNoise")
    noise_macro.location = (-1380, -40)
    noise_macro.inputs["Scale"].default_value = 26.0
    noise_macro.inputs["Detail"].default_value = 6.0
    noise_macro.inputs["Roughness"].default_value = 0.65
    nt.links.new(obj_vec, noise_macro.inputs["Vector"])

    noise_fine = nt.nodes.new("ShaderNodeTexNoise")
    noise_fine.location = (-1380, -260)
    noise_fine.inputs["Scale"].default_value = 140.0
    noise_fine.inputs["Detail"].default_value = 8.0
    noise_fine.inputs["Roughness"].default_value = 0.72
    nt.links.new(obj_vec, noise_fine.inputs["Vector"])

    # Perturbed object position for fluffy organic mask edges (zero hard paint lines!)
    n_shift = nt.nodes.new("ShaderNodeVectorMath")
    n_shift.operation = "ADD"
    n_shift.location = (-1140, -100)
    n_shift.inputs[1].default_value = (-0.5, -0.5, -0.5)
    nt.links.new(noise_macro.outputs["Color"], n_shift.inputs[0])

    n_scale = nt.nodes.new("ShaderNodeVectorMath")
    n_scale.operation = "SCALE"
    n_scale.location = (-980, -100)
    n_scale.inputs["Scale"].default_value = 0.032
    nt.links.new(n_shift.outputs["Vector"], n_scale.inputs[0])

    p_fuzz = nt.nodes.new("ShaderNodeVectorMath")
    p_fuzz.operation = "ADD"
    p_fuzz.location = (-820, 60)
    nt.links.new(obj_vec, p_fuzz.inputs[0])
    nt.links.new(n_scale.outputs["Vector"], p_fuzz.inputs[1])
    pf = p_fuzz.outputs["Vector"]

    # 1. Crown-to-body gradient: lighter sandy-taupe head smoothly into warm caramel torso/limbs
    z_grad = nt.nodes.new("ShaderNodeMapRange")
    z_grad.location = (-1080, 340)
    z_grad.interpolation_type = "SMOOTHSTEP"
    z_grad.clamp = True
    z_grad.inputs["From Min"].default_value = 0.34
    z_grad.inputs["From Max"].default_value = 0.62
    nt.links.new(sep.outputs["Z"], z_grad.inputs["Value"])

    coat_primary = _rgba(pal.get("coat_primary", (0.49, 0.36, 0.27)))
    coat_crown = _rgba(pal.get("coat_crown", (0.63, 0.51, 0.41)))
    coat_dark = _rgba(pal.get("coat_secondary", (0.38, 0.28, 0.21)))
    cream = _rgba(pal.get("cream_accent", (0.93, 0.87, 0.77)))
    blush = _rgba(pal.get("cheek_blush", (0.89, 0.56, 0.54)))
    inner_ear = _rgba(pal.get("inner_ear", (0.80, 0.50, 0.49)))
    brow = _rgba(pal.get("brow_dot", (0.91, 0.83, 0.72)))
    paw_pad = _rgba(pal.get("paw_pads", (0.33, 0.23, 0.18)))

    col = _mix_rgba(nt, z_grad.outputs["Result"], coat_primary, coat_crown, loc=(-620, 320))

    # Subtle plush fiber tonal variation
    fiber_mr = nt.nodes.new("ShaderNodeMapRange")
    fiber_mr.location = (-820, -260)
    fiber_mr.inputs["From Min"].default_value = 0.25
    fiber_mr.inputs["From Max"].default_value = 0.75
    fiber_mr.inputs["To Min"].default_value = 0.0
    fiber_mr.inputs["To Max"].default_value = 0.26
    fiber_mr.clamp = True
    nt.links.new(noise_fine.outputs["Fac"], fiber_mr.inputs["Value"])
    col = _mix_rgba(nt, fiber_mr.outputs["Result"], col, coat_dark, loc=(-440, 260))

    def coat_mask(region, vector, center, radii, inner, outer, loc):
        config = spec.get("markings", {}).get("coat_masks", {}).get(region)
        if config:
            (x, y, z), radii, inner, outer = config
            center = (-x if center[0] < 0 else x, y, z)
        return _ellipsoid_mask(nt, vector, center, tuple(radii), inner=inner, outer=outer, loc=loc)

    # 2. Cream lower face / muzzle / fluffy cheek tufts (feathered!)
    face_cream = coat_mask(
        "face", pf, (0.0, -0.115, 0.554), (0.315, 0.185, 0.102), inner=0.60, outer=1.02, loc=(-760, 560)
    )
    col = _mix_rgba(nt, face_cream, col, cream, loc=(-240, 420))

    # Paired patches share the same feathered edges as the muzzle.
    for patch in spec.get("markings", {}).get("patches", []):
        x, y, z = patch["center"]
        for side in (-1, 1) if x else (1,):
            mask = _ellipsoid_mask(nt, pf, (side*x, y, z), tuple(patch["radii"]),
                                   inner=patch.get("inner", 0.8), outer=1.0)
            col = _mix_rgba(nt, mask, col, _rgba(pal[patch["color"]]))

    # 3. Cream plush belly & chest tuft bib
    belly_cream = coat_mask(
        "belly", pf, (0.0, -0.160, 0.275), (0.142, 0.105, 0.205), inner=0.58, outer=1.00, loc=(-760, 820)
    )
    col = _mix_rgba(nt, belly_cream, col, cream, loc=(-60, 420))

    # 4. Soft oval cream eyebrow dots (matching Option C)
    brow_l = coat_mask(
        "brow", pf, (-0.088, -0.186, 0.706), (0.022, 0.045, 0.017), inner=0.35, outer=0.95, loc=(-760, 1080)
    )
    brow_r = coat_mask(
        "brow", pf, (0.088, -0.186, 0.706), (0.022, 0.045, 0.017), inner=0.35, outer=0.95, loc=(-760, 1280)
    )
    col = _mix_rgba(nt, brow_l, col, brow, loc=(80, 420))
    col = _mix_rgba(nt, brow_r, col, brow, loc=(220, 420))

    # 5. Soft watercolor rosy cheek blush
    blush_l = coat_mask(
        "blush", pf, (-0.150, -0.165, 0.578), (0.056, 0.072, 0.036), inner=0.18, outer=0.98, loc=(-760, 1480)
    )
    blush_r = coat_mask(
        "blush", pf, (0.150, -0.165, 0.578), (0.056, 0.072, 0.036), inner=0.18, outer=0.98, loc=(-760, 1680)
    )
    blush_l_s = nt.nodes.new("ShaderNodeMath")
    blush_l_s.operation = "MULTIPLY"
    blush_l_s.inputs[1].default_value = 0.62
    nt.links.new(blush_l, blush_l_s.inputs[0])
    blush_r_s = nt.nodes.new("ShaderNodeMath")
    blush_r_s.operation = "MULTIPLY"
    blush_r_s.inputs[1].default_value = 0.62
    nt.links.new(blush_r, blush_r_s.inputs[0])
    col = _mix_rgba(nt, blush_l_s.outputs["Value"], col, blush, loc=(320, 420))
    col = _mix_rgba(nt, blush_r_s.outputs["Value"], col, blush, loc=(420, 420))

    # 6. Dusty-rose inner ear concavity (configurable per species in spec.json markings)
    markings = spec.get("markings", {})
    ear_centers = markings.get(
        "ear_inner_centers", [[-0.192, -0.048, 0.752], [0.192, -0.048, 0.752]]
    )
    for center in ear_centers:
        radii = markings.get("ear_inner_radii", [0.036, 0.028, 0.038])
        mask = _ellipsoid_mask(nt, obj_vec, tuple(center), tuple(radii), inner=0.35, outer=0.92)
        col = _mix_rgba(nt, mask, col, inner_ear)

    # Optional: cream paw socks on front mittens & seated hind paws
    if markings.get("cream_socks", False):
        sock_col = _rgba(pal.get("paw_socks", pal.get("cream_accent", (0.92, 0.84, 0.72))))
        for sx in (-1.0, 1.0):
            s_hand = _ellipsoid_mask(
                nt, pf, (sx * 0.105, -0.232, 0.312), (0.064, 0.062, 0.056), inner=0.52, outer=0.96, loc=(-760, 2680)
            )
            s_foot = _ellipsoid_mask(
                nt, pf, (sx * 0.175, -0.188, 0.088), (0.084, 0.095, 0.095), inner=0.55, outer=0.96, loc=(-760, 2880)
            )
            col = _mix_rgba(nt, s_hand, col, sock_col, loc=(480, 180))
            col = _mix_rgba(nt, s_foot, col, sock_col, loc=(540, 180))

    # Optional: tabby forehead M-stripes, cheek stripes, tail rings & dark tail tip
    if markings.get("tabby_stripes", False):
        stripe_col = _rgba(pal.get("tabby_stripe", (0.14, 0.09, 0.06)))
        # Forehead M-stripes (center + left/right)
        fh_c = _ellipsoid_mask(
            nt, pf, (0.0, -0.182, 0.742), (0.017, 0.065, 0.058), inner=0.35, outer=0.95, loc=(-760, 3080)
        )
        fh_l = _ellipsoid_mask(
            nt, pf, (-0.048, -0.176, 0.742), (0.016, 0.065, 0.054), inner=0.35, outer=0.95, loc=(-760, 3280)
        )
        fh_r = _ellipsoid_mask(
            nt, pf, (0.048, -0.176, 0.742), (0.016, 0.065, 0.054), inner=0.35, outer=0.95, loc=(-760, 3480)
        )
        for m in (fh_c, fh_l, fh_r):
            col = _mix_rgba(nt, m, col, stripe_col, loc=(560, 420))
        # Cheek stripes (2 per side)
        for sx in (-1.0, 1.0):
            ch1 = _ellipsoid_mask(
                nt, pf, (sx * 0.195, -0.132, 0.618), (0.056, 0.036, 0.012), inner=0.32, outer=0.92, loc=(-760, 3680)
            )
            ch2 = _ellipsoid_mask(
                nt, pf, (sx * 0.196, -0.125, 0.590), (0.052, 0.036, 0.011), inner=0.32, outer=0.92, loc=(-760, 3880)
            )
            col = _mix_rgba(nt, ch1, col, stripe_col, loc=(580, 320))
            col = _mix_rgba(nt, ch2, col, stripe_col, loc=(600, 320))
        # Soft back stripes & upright cat tail rings + dark espresso tip
        for bz in (0.19, 0.29, 0.39):
            bk = _ellipsoid_mask(
                nt, pf, (0.0, 0.175, bz), (0.115, 0.085, 0.022), inner=0.35, outer=0.92, loc=(-760, 4080)
            )
            col = _mix_rgba(nt, bk, col, stripe_col, loc=(600, 200))
        for tc_pos in ((0.18, 0.175, 0.11), (0.31, 0.135, 0.21), (0.325, 0.105, 0.31)):
            tr = _ellipsoid_mask(
                nt, pf, tc_pos, (0.075, 0.075, 0.026), inner=0.35, outer=0.95, loc=(-760, 4280)
            )
            col = _mix_rgba(nt, tr, col, stripe_col, loc=(620, 200))
        tail_tip_m = _ellipsoid_mask(
            nt, pf, (0.285, 0.075, 0.415), (0.072, 0.072, 0.078), inner=0.45, outer=0.98, loc=(-760, 4480)
        )
        col = _mix_rgba(nt, tail_tip_m, col, stripe_col, loc=(640, 200))

    # 7. Darker plush hind-foot paw pad markings on upright forward-facing soles
    pad_l = coat_mask(
        "pad", obj_vec, (-0.175, -0.215, 0.068), (0.052, 0.045, 0.052), inner=0.32, outer=0.88, loc=(-760, 2280)
    )
    pad_r = coat_mask(
        "pad", obj_vec, (0.175, -0.215, 0.068), (0.052, 0.045, 0.052), inner=0.32, outer=0.88, loc=(-760, 2480)
    )
    col = _mix_rgba(nt, pad_l, col, paw_pad, loc=(460, 80))
    col = _mix_rgba(nt, pad_r, col, paw_pad, loc=(520, 80))

    nt.links.new(col, bsdf.inputs["Base Color"])
    _set_input(bsdf, "Metallic", 0.0)
    _set_input(bsdf, "Roughness", 0.94)
    _set_input(bsdf, "Sheen Weight", 0.85)
    _set_input(bsdf, "Sheen Roughness", 0.55)

    # Directional combed short-pile plush fur micro-bump -> baked tangent-space normal map
    mapping = nt.nodes.new("ShaderNodeMapping")
    mapping.location = (-1160, -520)
    mapping.inputs["Scale"].default_value = (1.6, 1.6, 0.55)
    nt.links.new(obj_vec, mapping.inputs["Vector"])

    fur_noise = nt.nodes.new("ShaderNodeTexNoise")
    fur_noise.location = (-940, -520)
    fur_noise.inputs["Scale"].default_value = 95.0
    fur_noise.inputs["Detail"].default_value = 8.0
    fur_noise.inputs["Roughness"].default_value = 0.72
    nt.links.new(mapping.outputs["Vector"], fur_noise.inputs["Vector"])

    soft_noise = nt.nodes.new("ShaderNodeTexNoise")
    soft_noise.location = (-940, -720)
    soft_noise.inputs["Scale"].default_value = 24.0
    soft_noise.inputs["Detail"].default_value = 4.0
    soft_noise.inputs["Roughness"].default_value = 0.55
    nt.links.new(mapping.outputs["Vector"], soft_noise.inputs["Vector"])

    bump_mix = nt.nodes.new("ShaderNodeMath")
    bump_mix.operation = "MULTIPLY_ADD"
    bump_mix.location = (-680, -580)
    bump_mix.inputs[1].default_value = 0.70
    nt.links.new(fur_noise.outputs["Fac"], bump_mix.inputs[0])
    nt.links.new(soft_noise.outputs["Fac"], bump_mix.inputs[2])

    bump = nt.nodes.new("ShaderNodeBump")
    bump.location = (280, -480)
    bump.inputs["Strength"].default_value = 0.58
    bump.inputs["Distance"].default_value = 0.010
    nt.links.new(bump_mix.outputs["Value"], bump.inputs["Height"])
    nt.links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])

    return mat


def _build_simple_material(name: str, color, roughness: float, sheen: float, bump_scale=None, bump_strength=0.0):
    mat, nt, bsdf, _ = _new_material(name)
    mat["altpet_sheen"] = float(sheen)
    _set_input(bsdf, "Base Color", _rgba(color))
    _set_input(bsdf, "Metallic", 0.0)
    _set_input(bsdf, "Roughness", float(roughness))
    if bump_scale is not None and bump_strength > 0.0:
        tc = nt.nodes.new("ShaderNodeTexCoord")
        n = nt.nodes.new("ShaderNodeTexNoise")
        n.inputs["Scale"].default_value = float(bump_scale)
        n.inputs["Detail"].default_value = 6.0
        n.inputs["Roughness"].default_value = 0.65
        b = nt.nodes.new("ShaderNodeBump")
        b.inputs["Strength"].default_value = float(bump_strength)
        b.inputs["Distance"].default_value = 0.006
        nt.links.new(tc.outputs["Object"], n.inputs["Vector"])
        nt.links.new(n.outputs["Fac"], b.inputs["Height"])
        nt.links.new(b.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def _build_eye_material(spec: dict):
    pal = spec["palette"]
    mat, nt, bsdf, _ = _new_material("src_eye_gloss")
    mat["altpet_sheen"] = 0.0
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    # Generated coordinates span the entire joined mesh during baking.
    coord = "Object" if "eye_z_range" in spec else "Generated"
    nt.links.new(tc.outputs[coord], sep.inputs["Vector"])
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.interpolation_type = "SMOOTHSTEP"
    mr.clamp = True
    low, high = spec.get("eye_z_range", (0.08, 0.42))
    mr.inputs["From Min"].default_value = low
    mr.inputs["From Max"].default_value = high
    mr.inputs["To Min"].default_value = 0.55
    mr.inputs["To Max"].default_value = 0.0
    nt.links.new(sep.outputs["Z"], mr.inputs["Value"])
    col = _mix_rgba(
        nt,
        mr.outputs["Result"],
        _rgba(pal.get("eye_base", (0.035, 0.025, 0.022))),
        _rgba(pal.get("eye_iris_rim", (0.30, 0.16, 0.09))),
    )
    nt.links.new(col, bsdf.inputs["Base Color"])
    _set_input(bsdf, "Metallic", 0.0)
    _set_input(bsdf, "Roughness", 0.04)
    return mat


def _build_shell_material(spec: dict):
    pal = spec["palette"]
    prop_rough = float(spec.get("signature_prop", {}).get("roughness", 0.66))
    mat, nt, bsdf, _ = _new_material("src_clam_shell")
    mat["altpet_sheen"] = 0.0
    tc = nt.nodes.new("ShaderNodeTexCoord")
    ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
    ao.samples = 8
    ao.inputs["Distance"].default_value = 0.032
    mr = nt.nodes.new("ShaderNodeMapRange")
    mr.interpolation_type = "SMOOTHSTEP"
    mr.clamp = True
    mr.inputs["From Min"].default_value = 0.42
    mr.inputs["From Max"].default_value = 0.92
    nt.links.new(ao.outputs["AO"], mr.inputs["Value"])
    col = _mix_rgba(
        nt,
        mr.outputs["Result"],
        _rgba(pal.get("prop_crevice", (0.78, 0.70, 0.58))),
        _rgba(pal.get("prop_base", (0.94, 0.89, 0.79))),
    )
    nt.links.new(col, bsdf.inputs["Base Color"])
    _set_input(bsdf, "Metallic", 0.0)
    _set_input(bsdf, "Roughness", prop_rough)
    n = nt.nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = 65.0
    n.inputs["Detail"].default_value = 5.0
    b = nt.nodes.new("ShaderNodeBump")
    b.inputs["Strength"].default_value = 0.16
    b.inputs["Distance"].default_value = 0.004
    nt.links.new(tc.outputs["Object"], n.inputs["Vector"])
    nt.links.new(n.outputs["Fac"], b.inputs["Height"])
    nt.links.new(b.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def _build_eyelid_material(spec: dict):
    pal = spec["palette"]
    mat, nt, bsdf, _ = _new_material("src_eyelid_plush")
    mat["altpet_sheen"] = 1.0
    tc = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(tc.outputs["Generated"], sep.inputs["Vector"])
    # Subtle dark espresso lash rim along the lower lid edge when rotated closed
    # (in rest pose, tucked back-up inside head, this is the low-Z edge)
    lash_mr = nt.nodes.new("ShaderNodeMapRange")
    lash_mr.interpolation_type = "SMOOTHSTEP"
    lash_mr.clamp = True
    lash_mr.inputs["From Min"].default_value = 0.0
    lash_mr.inputs["From Max"].default_value = 0.16
    lash_mr.inputs["To Min"].default_value = 1.0
    lash_mr.inputs["To Max"].default_value = 0.0
    nt.links.new(sep.outputs["Z"], lash_mr.inputs["Value"])
    col = _mix_rgba(
        nt,
        lash_mr.outputs["Result"],
        _rgba(pal.get("lid", pal.get("coat_crown", (0.46, 0.32, 0.23)))),
        _rgba(pal.get("mouth", (0.14, 0.08, 0.06))),
    )
    nt.links.new(col, bsdf.inputs["Base Color"])
    _set_input(bsdf, "Metallic", 0.0)
    _set_input(bsdf, "Roughness", 0.92)
    n = nt.nodes.new("ShaderNodeTexNoise")
    n.inputs["Scale"].default_value = 110.0
    n.inputs["Detail"].default_value = 6.0
    n.inputs["Roughness"].default_value = 0.65
    b = nt.nodes.new("ShaderNodeBump")
    b.inputs["Strength"].default_value = 0.28
    b.inputs["Distance"].default_value = 0.006
    nt.links.new(tc.outputs["Object"], n.inputs["Vector"])
    nt.links.new(n.outputs["Fac"], b.inputs["Height"])
    nt.links.new(b.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def _build_prop_material(spec: dict):
    prop_cfg = spec.get("signature_prop", {})
    style = prop_cfg.get("style", "shell")
    if style == "yarn":
        pal = spec["palette"]
        prop_rough = float(prop_cfg.get("roughness", 0.88))
        prop_sheen = float(prop_cfg.get("sheen", 0.65))
        mat, nt, bsdf, _ = _new_material("src_yarn_ball")
        mat["altpet_sheen"] = prop_sheen
        tc = nt.nodes.new("ShaderNodeTexCoord")
        ao = nt.nodes.new("ShaderNodeAmbientOcclusion")
        ao.samples = 8
        ao.inputs["Distance"].default_value = 0.025
        mr = nt.nodes.new("ShaderNodeMapRange")
        mr.interpolation_type = "SMOOTHSTEP"
        mr.clamp = True
        mr.inputs["From Min"].default_value = 0.35
        mr.inputs["From Max"].default_value = 0.90
        nt.links.new(ao.outputs["AO"], mr.inputs["Value"])
        col = _mix_rgba(
            nt,
            mr.outputs["Result"],
            _rgba(pal.get("prop_crevice", (0.30, 0.05, 0.08))),
            _rgba(pal.get("prop_base", (0.62, 0.12, 0.19))),
        )
        # Subtle coral-pink yarn strand highlight variation
        strand_n = nt.nodes.new("ShaderNodeTexNoise")
        strand_n.inputs["Scale"].default_value = 48.0
        strand_n.inputs["Detail"].default_value = 7.0
        strand_n.inputs["Roughness"].default_value = 0.72
        nt.links.new(tc.outputs["Object"], strand_n.inputs["Vector"])
        hi_mr = nt.nodes.new("ShaderNodeMapRange")
        hi_mr.interpolation_type = "SMOOTHSTEP"
        hi_mr.clamp = True
        hi_mr.inputs["From Min"].default_value = 0.56
        hi_mr.inputs["From Max"].default_value = 0.86
        hi_mr.inputs["To Min"].default_value = 0.0
        hi_mr.inputs["To Max"].default_value = 0.42
        nt.links.new(strand_n.outputs["Fac"], hi_mr.inputs["Value"])
        col = _mix_rgba(
            nt,
            hi_mr.outputs["Result"],
            col,
            _rgba(pal.get("prop_accent", (0.88, 0.38, 0.36))),
        )
        nt.links.new(col, bsdf.inputs["Base Color"])
        _set_input(bsdf, "Metallic", 0.0)
        _set_input(bsdf, "Roughness", prop_rough)
        b = nt.nodes.new("ShaderNodeBump")
        b.inputs["Strength"].default_value = 0.45
        b.inputs["Distance"].default_value = 0.008
        nt.links.new(strand_n.outputs["Fac"], b.inputs["Height"])
        nt.links.new(b.outputs["Normal"], bsdf.inputs["Normal"])
        return mat
    return _build_shell_material(spec)


def assign_source_materials(spec: dict, meshes: list):
    pal = spec["palette"]
    prop_name = spec.get("signature_prop", {}).get("name", "clam_shell")

    mat_body = _build_body_plush_material(spec)
    mat_lid = _build_eyelid_material(spec)
    mat_eye = _build_eye_material(spec)
    mat_shine = _build_simple_material("src_eye_shine", (0.99, 0.99, 1.0), 0.04, 0.0)
    mat_nose = _build_simple_material(
        "src_nose_gloss", pal.get("nose", (0.15, 0.10, 0.09)), 0.14, 0.0
    )
    mat_mouth = _build_simple_material(
        "src_mouth", pal.get("mouth", (0.18, 0.11, 0.09)), 0.55, 0.0
    )
    mat_whisker = _build_simple_material(
        "src_whisker", pal.get("whiskers", (0.96, 0.93, 0.88)), 0.58, 0.0
    )
    mat_prop = _build_prop_material(spec)
    details = {
        name: _build_simple_material("src_" + name, pal[color], roughness, 0.0)
        for name, (color, roughness) in spec.get("details", {}).items()
    }

    for obj in meshes:
        obj.data.materials.clear()
        if obj.name in details:
            obj.data.materials.append(details[obj.name])
        elif obj.name == "body":
            obj.data.materials.append(mat_body)
        elif obj.name.startswith("eyelid_"):
            obj.data.materials.append(mat_lid)
        elif obj.name.startswith("eye_"):
            obj.data.materials.append(mat_eye)
        elif obj.name.startswith("shine_"):
            obj.data.materials.append(mat_shine)
        elif obj.name == "nose":
            obj.data.materials.append(mat_nose)
        elif obj.name.startswith("mouth_"):
            obj.data.materials.append(mat_mouth)
        elif obj.name.startswith("whisker_"):
            obj.data.materials.append(mat_whisker)
        elif obj.name == prop_name:
            obj.data.materials.append(mat_prop)
        else:
            obj.data.materials.append(mat_body)


def join_and_pack_uvs(meshes: list, arm_obj, resolution: int, margin_px: int):
    # Ensure UVMap exists on every mesh and do smart project per part with clean island margins
    for obj in meshes:
        if not obj.data.uv_layers:
            obj.data.uv_layers.new(name="UVMap")
        else:
            obj.data.uv_layers[0].name = "UVMap"

    bpy.ops.object.select_all(action="DESELECT")
    for obj in meshes:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = next(m for m in meshes if m.name == "body")
    bpy.ops.object.join()

    joined = bpy.context.view_layer.objects.active
    joined.name = "pal_mesh"
    joined.data.name = "pal_mesh"

    # Unwrap all polygons into one unified non-overlapping [0, 1]^2 atlas
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    island_margin = max(0.004, (margin_px + 1.0) / float(resolution))
    bpy.ops.uv.smart_project(
        angle_limit=1.15, island_margin=island_margin, scale_to_bounds=False
    )
    bpy.ops.uv.pack_islands(margin=island_margin, rotate=True)
    bpy.ops.object.mode_set(mode="OBJECT")

    # Guarantee smooth shading across plush forms
    bpy.ops.object.shade_smooth()
    return joined


def _create_bake_image(name: str, res: int, is_srgb: bool):
    img = bpy.data.images.new(name=name, width=res, height=res, alpha=False, float_buffer=False)
    img.colorspace_settings.name = "sRGB" if is_srgb else "Non-Color"
    return img


def _set_active_bake_node(materials, image):
    temp_nodes = []
    for mat in materials:
        nt = mat.node_tree
        node = nt.nodes.new("ShaderNodeTexImage")
        node.name = "__temp_bake_target__"
        node.image = image
        for n in nt.nodes:
            n.select = False
        node.select = True
        nt.nodes.active = node
        temp_nodes.append((nt, node))
    return temp_nodes


def _remove_temp_nodes(temp_nodes):
    for nt, node in temp_nodes:
        nt.nodes.remove(node)


def bake_plush_textures(joined_obj, spec: dict, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)
    bake_cfg = spec.get("bake", {})
    res = int(bake_cfg.get("resolution", 1024))
    samples = int(bake_cfg.get("samples", 64))
    margin_px = int(bake_cfg.get("margin_px", 6))

    _ensure_cycles_engine()
    scene = bpy.context.scene
    scene.cycles.samples = samples
    scene.render.bake.margin = margin_px
    scene.render.bake.margin_type = "EXTEND"
    scene.render.bake.use_clear = True

    mats = [slot.material for slot in joined_obj.material_slots if slot.material is not None]

    bpy.ops.object.select_all(action="DESELECT")
    joined_obj.select_set(True)
    bpy.context.view_layer.objects.active = joined_obj

    base_img = _create_bake_image("base_color", res, True)
    norm_img = _create_bake_image("normal", res, False)
    ao_img = _create_bake_image("ao_tmp", res, False)
    rough_img = _create_bake_image("rough_tmp", res, False)
    sheen_img = _create_bake_image("sheen_tmp", res, False)

    # 1. Base Color (DIFFUSE color only)
    print(f"[bake] Baking base_color ({res}x{res})...")
    temps = _set_active_bake_node(mats, base_img)
    scene.render.bake.use_pass_direct = False
    scene.render.bake.use_pass_indirect = False
    scene.render.bake.use_pass_color = True
    bpy.ops.object.bake(type="DIFFUSE", margin=margin_px, use_clear=True)
    _remove_temp_nodes(temps)

    # 2. Normal (tangent-space MikkTSpace)
    print(f"[bake] Baking normal ({res}x{res})...")
    temps = _set_active_bake_node(mats, norm_img)
    bpy.ops.object.bake(type="NORMAL", normal_space="TANGENT", margin=margin_px, use_clear=True)
    _remove_temp_nodes(temps)

    # 3. Roughness
    print(f"[bake] Baking roughness ({res}x{res})...")
    temps = _set_active_bake_node(mats, rough_img)
    bpy.ops.object.bake(type="ROUGHNESS", margin=margin_px, use_clear=True)
    _remove_temp_nodes(temps)

    # 4. Cycles Ambient Occlusion (temporarily lift tucked eyelid verts into open air
    # so they neither bake pitch-black interior AO nor shadow the eye sockets)
    print(f"[bake] Baking AO ({res}x{res}, {min(samples, 32)} samples)...")
    lid_vg_indices = {
        joined_obj.vertex_groups[name].index
        for name in ("eyelid_l", "eyelid_r")
        if name in joined_obj.vertex_groups
    }
    saved_lid_coords = []
    if lid_vg_indices:
        for v in joined_obj.data.vertices:
            if any(g.group in lid_vg_indices and g.weight > 0.5 for g in v.groups):
                saved_lid_coords.append((v.index, v.co.copy()))
                v.co.z += 2.0
        joined_obj.data.update()
    scene.cycles.samples = min(samples, 32)
    temps = _set_active_bake_node(mats, ao_img)
    bpy.ops.object.bake(type="AO", margin=margin_px, use_clear=True)
    _remove_temp_nodes(temps)
    if saved_lid_coords:
        for idx, co in saved_lid_coords:
            joined_obj.data.vertices[idx].co = co
        joined_obj.data.update()
    scene.cycles.samples = samples

    # 5. Sheen Mask via temporary EMIT override
    print(f"[bake] Baking plush sheen mask ({res}x{res})...")
    saved_links = []
    emit_nodes = []
    for mat in mats:
        nt = mat.node_tree
        out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
        prev_link = out.inputs["Surface"].links[0] if out.inputs["Surface"].is_linked else None
        prev_sock = prev_link.from_socket if prev_link else None
        saved_links.append((nt, out, prev_sock))
        em = nt.nodes.new("ShaderNodeEmission")
        val = float(mat.get("altpet_sheen", 0.0))
        em.inputs["Color"].default_value = (val, val, val, 1.0)
        em.inputs["Strength"].default_value = 1.0
        nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
        emit_nodes.append((nt, em))

    temps = _set_active_bake_node(mats, sheen_img)
    bpy.ops.object.bake(type="EMIT", margin=margin_px, use_clear=True)
    _remove_temp_nodes(temps)
    for nt, out, prev_sock in saved_links:
        if prev_sock is not None:
            nt.links.new(prev_sock, out.inputs["Surface"])
    for nt, em in emit_nodes:
        nt.nodes.remove(em)

    # Pack ORM (R = AO, G = Roughness, B = Plush Sheen Mask, A = 1.0)
    ao_px = np.array(ao_img.pixels[:], dtype=np.float32).reshape((res, res, 4))
    rg_px = np.array(rough_img.pixels[:], dtype=np.float32).reshape((res, res, 4))
    sh_px = np.array(sheen_img.pixels[:], dtype=np.float32).reshape((res, res, 4))

    orm_px = np.empty((res, res, 4), dtype=np.float32)
    orm_px[:, :, 0] = np.clip(ao_px[:, :, 0], 0.15, 1.0)
    orm_px[:, :, 1] = np.clip(rg_px[:, :, 0], 0.04, 1.0)
    orm_px[:, :, 2] = np.clip(sh_px[:, :, 0], 0.0, 1.0)
    orm_px[:, :, 3] = 1.0

    orm_img = _create_bake_image("orm", res, False)
    orm_img.pixels.foreach_set(orm_px.ravel())

    base_path = os.path.join(out_dir, "base_color.png")
    norm_path = os.path.join(out_dir, "normal.png")
    orm_path = os.path.join(out_dir, "orm.png")

    base_img.filepath_raw = base_path
    base_img.file_format = "PNG"
    base_img.save()

    norm_img.filepath_raw = norm_path
    norm_img.file_format = "PNG"
    norm_img.save()

    orm_img.filepath_raw = orm_path
    orm_img.file_format = "PNG"
    orm_img.save()

    for tmp in (ao_img, rough_img, sheen_img):
        bpy.data.images.remove(tmp)

    print(f"[bake] Saved {base_path}, {norm_path}, {orm_path}")
    return base_path, norm_path, orm_path


def apply_baked_plush_material(joined_obj, base_path: str, norm_path: str, orm_path: str):
    """Replaces procedural source slots with one baked PBR material for preview & glTF export."""
    mat, nt, bsdf, out = _new_material("pal_plush_pbr")

    base_img = bpy.data.images.load(base_path, check_existing=True)
    base_img.colorspace_settings.name = "sRGB"
    base_img.pack()

    norm_img = bpy.data.images.load(norm_path, check_existing=True)
    norm_img.colorspace_settings.name = "Non-Color"
    norm_img.pack()

    orm_img = bpy.data.images.load(orm_path, check_existing=True)
    orm_img.colorspace_settings.name = "Non-Color"
    orm_img.pack()

    tex_base = nt.nodes.new("ShaderNodeTexImage")
    tex_base.location = (-360, 260)
    tex_base.image = base_img
    nt.links.new(tex_base.outputs["Color"], bsdf.inputs["Base Color"])

    tex_norm = nt.nodes.new("ShaderNodeTexImage")
    tex_norm.location = (-360, -280)
    tex_norm.image = norm_img
    nmap = nt.nodes.new("ShaderNodeNormalMap")
    nmap.location = (40, -280)
    nmap.inputs["Strength"].default_value = 1.0
    nt.links.new(tex_norm.outputs["Color"], nmap.inputs["Color"])
    nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    tex_orm = nt.nodes.new("ShaderNodeTexImage")
    tex_orm.location = (-360, -10)
    tex_orm.name = "orm_tex_node"
    tex_orm.image = orm_img
    sep = nt.nodes.new("ShaderNodeSeparateColor")
    sep.location = (40, -10)
    sep.name = "orm_sep_node"
    nt.links.new(tex_orm.outputs["Color"], sep.inputs["Color"])
    nt.links.new(sep.outputs["Green"], bsdf.inputs["Roughness"])

    # Preview mode: Metallic=0, Sheen driven by ORM.B
    _set_input(bsdf, "Metallic", 0.0)
    if "Sheen Weight" in bsdf.inputs:
        nt.links.new(sep.outputs["Blue"], bsdf.inputs["Sheen Weight"])
    if "Sheen Roughness" in bsdf.inputs:
        bsdf.inputs["Sheen Roughness"].default_value = 0.55

    # glTF AO output node (if Blender's glTF addon exposes it)
    try:
        gltf_out = nt.nodes.new("ShaderNodeOutputMaterial")
        gltf_out.location = (900, -240)
        # Try native glTF Settings node group if present
        nt.nodes.remove(gltf_out)
    except Exception:
        pass

    joined_obj.data.materials.clear()
    joined_obj.data.materials.append(mat)
    return mat
