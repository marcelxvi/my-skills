---
name: nano-hunyuan-3d-assets
description: Reconstruct original plush characters and organic 3D assets from Nano Banana references using Hunyuan3D-2mv on Colab, then compare, assemble, texture, rig and validate them in Blender. Use for new or revised character GLBs, organic props and wearables, or the Colab and Blender pipeline itself.
---

# Nano Banana → Hunyuan3D-2mv → Blender

1. Read the target project's style, coordinate, texture and rig requirements. Generate matching orthographic front, left and back views for a new character, or reuse its approved reference. Follow the project’s convention for reference approval before spending GPU credits.
2. Use [the repeatable build](references/repeatable-build.md). `scripts/reconstruct.py` prepares the views and tries **A100 → L4 → high-RAM T4**. The first quality pass uses the full FP16 multiview model, octree 512, 4000 decoding points per chunk and multiple seeds. Recover completed meshes before shutting down a failed run. Use no local GPU fallback for this workflow.
3. Use `scripts/render_review.py` to compare front, side, rear and hero clay renders. Pick the strongest reconstruction across views before doing the detailed rig and bake. For plush characters, keep the head, neck, torso and seated feet connected. Fit the arms, eyelids, signature prop and any articulated tail as separate parts.
4. Put character-specific fits, colors, markings and landmarks in the project profile. Use the shared builder for assembly, PBR baking and export validation. Preserve the reference views as the texture source. Evaluate Hunyuan Paint in a separate run if there is a specific surface that would benefit.
5. Review the intended renderer at its shipping size and in motion. Check the face and all silhouettes, closed eyelids, paw motion, tail attachment and wearable clearances. Record the chosen GPU, seed, settings, fit measurements and review artifacts.

For general prop reconstruction or a single-view experiment use `scripts/colab_generate.py` and `scripts/prepare_and_texture.py`. Use the project’s precision modeling workflow when exact hard-surface geometry matters. [Prompt templates](references/prompt-templates.md) cover reference generation for several asset types.
