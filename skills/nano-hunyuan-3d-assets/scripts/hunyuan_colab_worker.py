"""Remote Colab GPU worker for Hunyuan3D-2 shape generation (+ optional CUDA paint).

Executed inside a Colab GPU session by `colab_generate.py` via `colab exec -f`.
Reads its batch manifest from the JSON path in env var HUNYUAN_JOB_JSON
(default: /content/hunyuan_job.json) and writes results to /content/hunyuan_results.json.
"""

from __future__ import annotations

import gc
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_DIR = Path("/content/Hunyuan3D-2")
RESULT_PATH = Path("/content/hunyuan_results.json")


def log(msg: str) -> None:
    print(f"[hy3d-colab] {msg}", flush=True)


def run_cmd(cmd: list[str], cwd: Path | None = None, check: bool = True) -> subprocess.CompletedProcess:
    log(f"$ {' '.join(cmd)}")
    proc = subprocess.run(cmd, cwd=str(cwd) if cwd else None, text=True)
    if check and proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}")
    return proc


def pip_install(packages: list[str], no_build_isolation: bool = False) -> None:
    if shutil.which("uv"):
        cmd = ["uv", "pip", "install", "--system", "-q"]
    else:
        cmd = [sys.executable, "-m", "pip", "install", "-q"]
    if no_build_isolation:
        cmd.append("--no-build-isolation")
    cmd.extend(packages)
    run_cmd(cmd)


def ensure_repo_and_deps(need_paint: bool) -> None:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU detected in Colab session! Allocate with --gpu L4 (or T4/A100).")
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    log(f"PyTorch {torch.__version__} | CUDA {torch.version.cuda} | GPU: {gpu_name} ({vram_gb:.1f} GB)")

    if not REPO_DIR.exists():
        log("Cloning Tencent-Hunyuan/Hunyuan3D-2...")
        run_cmd(["git", "clone", "--depth", "1", "https://github.com/Tencent-Hunyuan/Hunyuan3D-2.git", str(REPO_DIR)])
    else:
        log("Reusing existing /content/Hunyuan3D-2 checkout.")

    if str(REPO_DIR) not in sys.path:
        sys.path.insert(0, str(REPO_DIR))

    # Install lightweight missing dependencies without clobbering Colab's preinstalled CUDA PyTorch.
    try:
        import hy3dgen.shapegen  # noqa: F401
        import rembg  # noqa: F401
        import trimesh  # noqa: F401
        log("Shape-gen dependencies already installed.")
    except Exception:
        log("Installing Hunyuan3D-2 shape-gen dependencies...")
        pip_install([
            "diffusers==0.32.2",
            "transformers==4.49.0",
            "huggingface-hub==0.36.2",
            "tokenizers==0.21.4",
            "numpy<2.6",
            "accelerate>=1.0.0",
            "einops",
            "omegaconf",
            "trimesh",
            "pymeshlab",
            "pygltflib",
            "scikit-image",
            "rembg",
            "onnxruntime",
            "opencv-python-headless",
        ])

    if need_paint:
        pip_install(["ninja", "pybind11", "xatlas"])
        # Native CUDA texture painting extensions (custom_rasterizer + differentiable_renderer).
        try:
            import custom_rasterizer  # noqa: F401
            log("custom_rasterizer already installed.")
        except Exception:
            log("Building custom_rasterizer for CUDA texture painting...")
            cr_dir = REPO_DIR / "hy3dgen" / "texgen" / "custom_rasterizer"
            run_cmd([sys.executable, "-m", "pip", "install", "-q", "--no-build-isolation", "."], cwd=cr_dir)

        try:
            from hy3dgen.texgen.differentiable_renderer import mesh_processor  # noqa: F401
            log("mesh_processor already installed.")
        except Exception:
            log("Building differentiable_renderer (mesh_processor)...")
            dr_dir = REPO_DIR / "hy3dgen" / "texgen" / "differentiable_renderer"
            if (dr_dir / "setup.py").exists():
                run_cmd([sys.executable, "setup.py", "build_ext", "--inplace"], cwd=dr_dir)
                run_cmd([sys.executable, "-m", "pip", "install", "-q", "--no-build-isolation", "."], cwd=dr_dir)
            elif (dr_dir / "compile_mesh_painter.sh").exists():
                run_cmd(["bash", "compile_mesh_painter.sh"], cwd=dr_dir)


def main() -> None:
    import torch
    from PIL import Image

    job_path = Path(os.environ.get("HUNYUAN_JOB_JSON", "/content/hunyuan_job.json"))
    if not job_path.exists():
        raise FileNotFoundError(f"Job manifest not found: {job_path}")

    config = json.loads(job_path.read_text(encoding="utf-8"))
    jobs: list[dict] = config["jobs"]
    need_paint = any(j.get("paint", False) for j in jobs)

    ensure_repo_and_deps(need_paint=need_paint)

    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
    from rembg import remove

    # Stage 1: Prepare cutouts and generate raw 3D shapes (keep shape pipeline loaded once for all jobs).
    prepared_images: dict[str, Image.Image] = {}
    results: list[dict] = []

    model_id = config.get("model", "tencent/Hunyuan3D-2")
    subfolder = config.get("subfolder", "hunyuan3d-dit-v2-0")

    log(f"Loading shape pipeline {model_id}/{subfolder} (FP16)...")
    t0 = time.time()
    shape_pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
        model_id,
        subfolder=subfolder,
        use_safetensors=True,
        torch_dtype=torch.float16,
    )
    shape_pipe.to("cuda")
    log(f"Shape pipeline ready in {time.time() - t0:.1f}s")

    for idx, job in enumerate(jobs, start=1):
        name = job.get("name", f"job_{idx}")
        in_path = Path(job["remote_input"])
        out_glb = Path(job["remote_output"])
        out_rgba = Path(job["remote_rgba"]) if job.get("remote_rgba") else None
        out_glb.parent.mkdir(parents=True, exist_ok=True)

        steps = int(job.get("steps", 35))
        octree = int(job.get("octree", 384))
        seed = int(job.get("seed", 42))
        gen = torch.Generator(device="cuda").manual_seed(seed)

        remote_views: dict[str, str] = job.get("remote_views") or {}
        if remote_views:
            views_imgs: dict[str, Image.Image] = {}
            for view_name, vpath in remote_views.items():
                vimg = Image.open(vpath).convert("RGBA")
                if not job.get("no_rembg", False):
                    log(f"[{idx}/{len(jobs)}] Removing background via rembg for {name} ({view_name})...")
                    vimg = remove(vimg)
                    if view_name == "front" and out_rgba:
                        out_rgba.parent.mkdir(parents=True, exist_ok=True)
                        vimg.save(out_rgba)
                views_imgs[view_name] = vimg
            prepared_images[name] = views_imgs["front"]
            shape_image = views_imgs
            log(f"[{idx}/{len(jobs)}] Generating multi-view shape ({list(views_imgs.keys())}) for {name} (steps={steps}, octree={octree}, seed={seed})...")
        else:
            img = Image.open(in_path).convert("RGBA")
            if not job.get("no_rembg", False):
                log(f"[{idx}/{len(jobs)}] Removing background via rembg for {name}...")
                img = remove(img)
                if out_rgba:
                    out_rgba.parent.mkdir(parents=True, exist_ok=True)
                    img.save(out_rgba)
            prepared_images[name] = img
            shape_image = img
            log(f"[{idx}/{len(jobs)}] Generating shape for {name} (steps={steps}, octree={octree}, seed={seed})...")

        t1 = time.time()
        mesh = shape_pipe(
            image=shape_image,
            num_inference_steps=steps,
            octree_resolution=octree,
            num_chunks=8000,
            generator=gen,
            output_type="trimesh",
        )[0]
        mesh.export(str(out_glb))
        elapsed = time.time() - t1
        log(f"[{idx}/{len(jobs)}] Shape done in {elapsed:.1f}s | verts={len(mesh.vertices)} faces={len(mesh.faces)} -> {out_glb}")

        results.append({
            "name": name,
            "remote_output": str(out_glb),
            "remote_rgba": str(out_rgba) if (out_rgba and out_rgba.exists()) else None,
            "remote_textured": None,
            "verts": int(len(mesh.vertices)),
            "faces": int(len(mesh.faces)),
            "shape_seconds": round(elapsed, 2),
        })

    # Stage 2 (optional): Free shape pipeline VRAM before loading Hunyuan3DPaintPipeline.
    if need_paint:
        log("Releasing shape pipeline VRAM before loading texture paint pipeline...")
        del shape_pipe
        gc.collect()
        torch.cuda.empty_cache()

        import trimesh
        from hy3dgen.shapegen import DegenerateFaceRemover, FaceReducer, FloaterRemover
        from hy3dgen.texgen import Hunyuan3DPaintPipeline

        floater_rm = FloaterRemover()
        degen_rm = DegenerateFaceRemover()
        face_reducer = FaceReducer()

        paint_model_id = config.get("paint_model", "tencent/Hunyuan3D-2")
        log(f"Loading Hunyuan3DPaintPipeline from {paint_model_id}...")
        tp0 = time.time()
        paint_pipe = Hunyuan3DPaintPipeline.from_pretrained(paint_model_id)
        log(f"Paint pipeline ready in {time.time() - tp0:.1f}s")

        for idx, (job, res) in enumerate(zip(jobs, results), start=1):
            if not job.get("paint", False):
                continue
            name = job.get("name", f"job_{idx}")
            raw_mesh = trimesh.load(job["remote_output"], force="mesh")
            max_faces = int(job.get("paint_max_faces", 40000))
            log(f"[{idx}/{len(jobs)}] Cleaning/reducing {name} ({len(raw_mesh.faces)} faces -> <= {max_faces}) for fast UV wrap & paint...")
            raw_mesh = floater_rm(raw_mesh)
            raw_mesh = degen_rm(raw_mesh)
            if len(raw_mesh.faces) > max_faces:
                raw_mesh = face_reducer(raw_mesh, max_facenum=max_faces)
            log(f"[{idx}/{len(jobs)}] Paint mesh ready: verts={len(raw_mesh.vertices)} faces={len(raw_mesh.faces)}")
            out_tex = Path(job["remote_textured"])
            out_tex.parent.mkdir(parents=True, exist_ok=True)

            log(f"[{idx}/{len(jobs)}] Painting textures for {name}...")
            t2 = time.time()
            textured_mesh = paint_pipe(raw_mesh, image=prepared_images[name])
            textured_mesh.export(str(out_tex))
            paint_elapsed = time.time() - t2
            res["remote_textured"] = str(out_tex)
            res["paint_seconds"] = round(paint_elapsed, 2)
            res["painted_verts"] = int(len(textured_mesh.vertices))
            res["painted_faces"] = int(len(textured_mesh.faces))
            log(f"[{idx}/{len(jobs)}] Painted in {paint_elapsed:.1f}s -> {out_tex}")

        del paint_pipe
        gc.collect()
        torch.cuda.empty_cache()

    RESULT_PATH.write_text(json.dumps({"results": results}, indent=2), encoding="utf-8")
    log(f"All jobs complete. Wrote summary -> {RESULT_PATH}")


if __name__ == "__main__":
    main()
