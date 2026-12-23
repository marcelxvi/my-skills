# Repeatable character build

Run commands from the project root. Resolve the skill folder from where your agent loaded `SKILL.md`. Here `$skill` points there and `$blender` points to Blender 5.3. Use an authenticated `colab` CLI and Python through uv.

```powershell
$species = 'raccoon'
$work = "target/species_v10/$species"
uv run --python 3.12 --no-project --with numpy --with scipy --with pillow python "$skill/scripts/reconstruct.py" $species --prepare-only
uv run --python 3.12 --no-project --with numpy --with scipy --with pillow python "$skill/scripts/reconstruct.py" $species
$meshes = (Get-ChildItem "$work/raw/$species-*.glb").FullName
& $blender --background --factory-startup --python-exit-code 1 --python "$skill/scripts/render_review.py" -- "$work/diag" @meshes
```

By default, the runner looks in `assets/pals/<id>/references/` for aligned 1024² `front.png`, `side_left.png` and `back.png`. Use `--refs`, `--work` and `--project` for other layouts. Keep crown and feet aligned, side facing left and tails consistent in chirality. Flood fill the white background and bleed nearby foreground pixels. Automatic background removal can erase pale fur.

Automatic GPU selection tries A100, L4 and high-RAM T4 once each for transient allocation failures. Authentication and entitlement errors stop the run. Use `--gpu T4` for an explicit request. High RAM describes system memory. The successful T4 quality recipe used octree 512 and 4000 decoding points per chunk. The defaults compare seed 42 at 45 steps with seeds 137 and 819 at 60 steps. Three 512 candidates on T4 can take about half an hour. Use `--candidate SEED:STEPS` to append or request particular candidates. Consider 384 only after an evidenced memory limit or if the user chooses the quality trade-off.

The worker loads one shape pipeline, uploads each view once and writes each seed atomically. The runner downloads completed shapes before releasing its session, even after a later seed fails. Rerun the same command to fill only missing results. Archive the work folder before changing references or the reconstruction recipe. In a hard interruption where cleanup cannot run, use `colab sessions` to find the printed session name, then stop only that session. Compare `colab usage` to the starting usage and preserve the log and provenance file.

## Profile and assembly

Copy `scripts/templates/species_profile.py` into the project and fill the style settings from the approved views and the selected raw shape. Use `resources/species-spec.template.json` as a starting point for the supplied 16-bone rig. Supply the project's canonical frame and spec by path if they are outside the defaults below. The defaults use `assets/pals/canonical_frame.json` and `assets/pals/<id>/spec.json`.

| Before baking | Profile adjustment |
| --- | --- |
| Crown, cheek and neck geometry | Align the head and torso independently of the tail. Fit the collar groove without breaking the continuous neck. |
| Fused acorn, sleeves or duplicate tail tip | Pull the fused detail into the body or cut and seal it. Refit separate appendages from the reference. Preserve feet in tail cuts. Check repaired volume and silhouette before decimation. |
| Dark mask shifts eye detection | Set left eye, right eye and nose X/Z positions with `bake.face_xz`. Sample matching eyelid fur with `bake.lid_color`. |
| Profile color crosses the face or paws | Fade the projections across turning surfaces and override the affected patch in the profile. Measure the body's rear baseline separately when a tail extends below its feet. |
| Collar clearance and moving joints | Match arm curves to shoulder/paw landmarks, keep the prop below the wearable clearance, and embed the tail at its root. Set `landmark_overrides` when default bone positions do not fit. |

Use the profile's required `build_signature_prop()` to return a closed prop and high-poly source. Optional hooks are `align(raw)`, `tail(raw)`, `finish_parts(parts, sources)` and `materials(source_materials, images, bounds)`. Adjust the profile rather than hardcoding one species into the common bake. Use a repair that preserves volume and silhouette when a voxel remesh is necessary. Validate the clean low-poly assembly before a full bake.

```powershell
& $blender --background --factory-startup --python-exit-code 1 --python "$skill/scripts/build.py" -- $profile $seed
```

Pass `--work`, `--project`, `--frame` or `--spec` after the profile and seed when needed. The output is `model.glb` in the work folder. The supplied profile uses an optional project-defined fit envelope, separate limb and lid weights, and a 2048² intermediate atlas reduced to 1024². Normal transfer isolates the interacting parts, then AO restores contact with duplicate casters hidden. Other project shaders may need a different channel packing. The included plush export uses ORM blue for sheen.

For general organic props, `scripts/colab_generate.py --manifest <jobs.json>` accepts `input`, `output` and optional `left`, `right`, `back`, `steps`, `octree`, `seed` and `no_rembg`. The accelerator fallback uses the same order. `--paint` builds CUDA extensions and evaluates Hunyuan Paint. Save the original shape before a painted comparison. Single-image Paint may make attractive front details while flattening the rear fur or changing markings. Use the reviewed source-view projection where it matches more closely. The generic `prepare_and_texture.py` handles separate prop cleanup and export.

For fitted wearables, pass the reference-pair manifest and staging directory to `fit_wearables.py <manifest> <stage> --prepare`. Each job has `name`, `input`, `back` and `output`. Run the generated `<stage>/jobs.json` through the general Colab runner. Then run `fit_wearables.py <manifest> <stage> --profile <wearable-style.py>` with Python 3.12, Pillow, NumPy, SciPy, trimesh, scikit-image and fast-simplification available. Use a Python version with wheels for these packages. The project profile supplies triangle `budgets`, `repair(name, mesh)`, `back_faces(name, mesh)` and `fit(name, mesh, project)`. The fit hook returns mesh, UVs, roughness and metallic. Export with Blender using `--python "$skill/scripts/export_wearables.py" -- <stage>`.

## Review

Compare all three reconstructed views and a three-quarter view. Judge the selected reference's proportions, markings and material roughness. Install as a candidate with a backup or use the project's preview mode. Verify the rest pose, closed eyelids, sleep, taps and wag with the finished atlas. Inspect the tail from behind while it animates, and check contacts at the eyewear, collar and signature prop. A passing envelope measures fit at rest. It does not measure likeness or animated clearance.
