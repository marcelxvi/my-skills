# Nano Banana Prompt Templates for Clean 3D Asset Reconstruction

When calling the `image-generator` subagent, pick the template that matches your stage.
**Rule of thumb:** *Dramatic mist/embers are great for concept approval — flat neutral studio backdrops are dramatically better for Hunyuan3D-2 and Blender albedo projection.*

## 1. Concept Ideation (3:4 Hero View — Pick Direction First)

```text
Generate a single high-resolution digital concept art image (vertical 3:4 portrait aspect ratio).
Subject: <DETAILED SUBJECT, SILHOUETTE, PROPORTIONS, ERA, TONE>.
Materials & Colors: <PRIMARY MATERIALS, METALS, FABRICS, ACCENT GLOWS, EXACT COLOR PALETTE>.
Composition: Full-body dynamic 3/4 view showing entire silhouette with clean breathing room around all edges.
Lighting: Moody dark-fantasy rim light with crisp readable material separation (metal vs. cloth vs. leather vs. crystal).
No text, no labels, no UI overlays, no watermarks.
```

## 2. Isolated 3D-Ready Front View (Best Input for Hunyuan3D-2 + Projection Bake)

```text
Generate a single high-resolution 3D modeling reference render (square 1:1 or 3:4 aspect ratio).
Subject: <SUBJECT> standing/oriented straight-on facing the camera in a clean neutral A-pose (if character) or upright centered hero pose (if prop/armor/creature).
Background: Solid flat uniform neutral light-grey studio background (#D0D3D8), completely empty — no floor shadows, no fog, no mist, no sparks, no particles, no props, no environment.
Framing: Entire object visible inside frame with generous 15% empty margin on all four sides.
Lighting: Soft even diffused studio lighting revealing true base albedo colors, textures, folds, carvings, and seams without harsh black shadows or blown-out white highlights.
3D-friendly design: Solid chunky readable silhouette (avoid ultra-thin dangling wires, loose hair wisps, or floating translucent halos). No text, no watermarks, no UI.
```

## 3. Matching Back View (Optional — Pass as `--back-image` to `prepare_and_texture.py`)

```text
Generate a single high-resolution back-view 3D reference render matching the exact proportions, silhouette, colors, and materials of <SUBJECT>.
Pose & Camera: Straight-on orthographic BACK view centered identically to the front view.
Background: Solid flat uniform neutral light-grey studio background (#D0D3D8), completely empty, no shadows, no fog, no particles.
Framing: Identical height and 15% margins as the front view.
Lighting: Soft even diffused studio lighting showing rear seam lines, clasps, cape/skirt drape, and material textures cleanly. No text, no watermarks.
```

## 4. Full Orthographic Turnaround Sheet (For Sculta / Blender / Manual Sculpt QA)

```text
Generate a single high-resolution character/prop turnaround reference sheet (landscape 16:9 aspect ratio).
Background: Clean uniform dark-slate studio background (#222428) with soft even studio lighting.
Layout: Three full views aligned horizontally at exact matching floor height — FRONT view (left), SIDE profile view (center), BACK view (right). Consistent silhouette, colors, and proportions across all three angles.
Details: <SUBJECT DESCRIPTION + MATERIALS + KEY ASYMMETRIES>.
No text labels, no callout arrows, no UI overlays, no watermarks.
```

## 5. Prop / Weapon Close-Up (Sculta Blueprint Reference)

```text
Generate a single high-resolution orthographic front concept render of a single <WEAPON / LANTERN / PROP>.
Background: Flat neutral dark-slate (#1E2025) or light-grey (#D0D3D8) studio background, no mist or particles.
Focus: Sharp structural silhouettes, beveled metallic edges, clear joints/collars, distinct material color coding (obsidian iron, tarnished brass/gold, leather grip, faceted crystal core).
No text, no callouts, no hand holding it, no watermarks.
```
