"""Copy into your project's style assets and fill in the reference measurements."""

SPECIES_ID = "replace-species-id"

SETTINGS = {
    "has_tail": True,
    "has_whiskers": False,
    # Measure fur_sample_xy, cream_sample_xy and optionally back_body_y.
    # Arm curves use Blender X/Y/Z in arms.ctrl_pts. Set matching landmark_overrides.
    # For a dark face mask provide bake.face_xz and a matching bake.lid_color.
}


def build_signature_prop():
    """Return a closed runtime prop and its separate high-resolution bake source."""
    raise NotImplementedError("Fit the species' reference prop below the wearable clearance.")
