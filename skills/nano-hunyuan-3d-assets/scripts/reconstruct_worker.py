"""Colab kernel entry point used by reconstruct.py."""
import json
from pathlib import Path
import shutil
import subprocess
import sys

import torch
from PIL import Image

WORK = Path("/content/hunyuan_plush")
SOURCE = Path("/content/Hunyuan3D-2")
MODEL = "tencent/Hunyuan3D-2mv"
SUBFOLDER = "hunyuan3d-dit-v2-mv"
MODEL_REVISION = "3a761b539b29fe4ff64714813aa9560fd66f5de0"


def main():
    if not torch.cuda.is_available():
        raise RuntimeError("The Colab runtime must provide a CUDA GPU.")
    if not SOURCE.exists():
        subprocess.run(["git", "clone", "--depth", "1",
                        "https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git", str(SOURCE)], check=True)
    pip = ["uv", "pip", "install", "--system"] if shutil.which("uv") else [sys.executable, "-m", "pip", "install"]
    subprocess.run([*pip, "diffusers==0.32.2", "transformers==4.49.0",
                    "huggingface-hub==0.36.2", "tokenizers==0.21.4", "numpy<2.6",
                    "accelerate>=1.0.0", "einops", "omegaconf", "trimesh",
                    "pymeshlab", "pygltflib", "scikit-image", "rembg", "onnxruntime",
                    "opencv-python-headless"], check=True)
    sys.path.insert(0, str(SOURCE))
    from huggingface_hub import snapshot_download
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

    provenance = {
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=SOURCE, text=True).strip(),
        "model": MODEL, "weights_revision": MODEL_REVISION, "subfolder": SUBFOLDER,
        "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda,
    }
    (WORK / "provenance.json").write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    print(provenance, flush=True)
    checkpoint = snapshot_download(MODEL, revision=MODEL_REVISION,
                                   allow_patterns=[f"{SUBFOLDER}/config.yaml", f"{SUBFOLDER}/model.fp16.safetensors"])
    pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        checkpoint, subfolder=SUBFOLDER, use_safetensors=True, dtype=torch.float16,
    )
    pipeline.to("cuda")
    config = json.loads((WORK / "jobs.json").read_text(encoding="utf-8"))
    for seed, steps in config["jobs"]:
        # Build a fresh input dict in case preprocessing mutates its contents.
        views = {name: Image.open(WORK / f"{view}.png").convert("RGBA")
                 for name, view in (("front", "front"), ("back", "back"), ("left", "side_left"))}
        print(f"Seed {seed}, {steps} steps, octree {config['octree']}", flush=True)
        mesh = pipeline(
            image=views, num_inference_steps=steps, octree_resolution=config["octree"],
            num_chunks=config["chunks"], generator=torch.Generator(device="cuda").manual_seed(seed),
            output_type="trimesh",
        )[0]
        if not len(mesh.faces):
            raise RuntimeError(f"Seed {seed} returned an empty mesh.")
        temp = WORK / f"{seed}.part.glb"
        mesh.export(str(temp))
        temp.replace(WORK / f"{seed}.glb")
        print(f"Saved seed {seed} with {len(mesh.faces):,} triangles", flush=True)


if __name__ == "__main__":
    main()
