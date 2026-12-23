"""Local orchestrator to offload Hunyuan3D-2 generation to Google Colab via `colab` CLI.

Guarantees the Colab GPU session is stopped in a `finally:` block (unless --keep is passed)
so idle VMs never leak compute units.

Single asset example (multi-view recommended — auto-selects Hunyuan3D-2mv):
  python colab_generate.py --input front.png --back back.png --output raw.glb
  python colab_generate.py --input front.png --back back.png --left left.png --output raw.glb

Single-view example (simple props):
  python colab_generate.py --input concept.jpg --output raw.glb

With optional native CUDA texture painting on L4:
  python colab_generate.py --input front.png --back back.png --output raw.glb --paint

Batch example (loads VM & model ONCE for multiple assets):
  python colab_generate.py --manifest batch_jobs.json --gpu L4

Manifest JSON format:
  [
    {"input": "a_front.png", "back": "a_back.png", "left": "a_left.png", "output": "out/a_raw.glb", "steps": 35, "octree": 384, "paint": false},
    {"input": "b_front.png", "output": "out/b_raw.glb", "steps": 40, "octree": 384, "paint": true}
  ]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
import uuid
from datetime import datetime
from pathlib import Path
from reconstruct import try_allocate

WORKER_SCRIPT = Path(__file__).resolve().parent / "hunyuan_colab_worker.py"
REMOTE_WORK_DIR = "/content/hy3d_work"
REMOTE_JOB_JSON = "/content/hunyuan_job.json"
REMOTE_RESULTS_JSON = "/content/hunyuan_results.json"


def run_colab(args: list[str], check: bool = True, capture: bool = False) -> subprocess.CompletedProcess:
    cmd = ["colab", *args]
    print(f"[local] $ {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, text=True, capture_output=capture)
    if capture and proc.stdout:
        print(proc.stdout.strip(), flush=True)
    if capture and proc.stderr:
        print(proc.stderr.strip(), file=sys.stderr, flush=True)
    if check and proc.returncode != 0:
        raise RuntimeError(f"colab command failed ({proc.returncode}): {' '.join(cmd)}")
    return proc


def show_usage(label: str) -> None:
    print(f"\n[local] --- Colab usage ({label}) ---", flush=True)
    run_colab(["usage"], check=False)


def _collect_extra_views(idx: int, item: dict) -> tuple[dict[str, str], dict[str, str]]:
    local_views: dict[str, str] = {}
    remote_views: dict[str, str] = {}
    for view in ("back", "left", "right"):
        raw = item.get(view)
        if not raw:
            continue
        vpath = Path(raw).resolve()
        if not vpath.exists():
            raise FileNotFoundError(f"{view} view image not found (job {idx}): {vpath}")
        local_views[view] = str(vpath)
        remote_views[view] = f"{REMOTE_WORK_DIR}/{idx:02d}_{view}_{vpath.name}"
    return local_views, remote_views


def build_jobs(args: argparse.Namespace) -> list[dict]:
    jobs: list[dict] = []
    if args.manifest:
        manifest_path = Path(args.manifest).resolve()
        if not manifest_path.exists():
            raise FileNotFoundError(f"Manifest not found: {manifest_path}")
        raw_items = json.loads(manifest_path.read_text(encoding="utf-8"))
        if not isinstance(raw_items, list) or not raw_items:
            raise ValueError("Manifest JSON must be a non-empty list of job objects.")
        for idx, item in enumerate(raw_items, start=1):
            in_path = Path(item["input"]).resolve()
            out_path = Path(item["output"]).resolve()
            if not in_path.exists():
                raise FileNotFoundError(f"Input image not found (job {idx}): {in_path}")
            name = item.get("name") or out_path.stem
            local_extra, remote_extra = _collect_extra_views(idx, item)
            local_views = {"front": str(in_path), **local_extra} if local_extra else {}
            remote_views = {
                "front": f"{REMOTE_WORK_DIR}/{idx:02d}_{in_path.name}",
                **remote_extra,
            } if remote_extra else {}
            jobs.append({
                "index": idx,
                "name": name,
                "local_input": str(in_path),
                "local_output": str(out_path),
                "local_rgba": str(out_path.with_suffix(".rgba.png")),
                "local_textured": str(out_path.with_name(f"{out_path.stem}_textured.glb")),
                "remote_input": f"{REMOTE_WORK_DIR}/{idx:02d}_{in_path.name}",
                "remote_output": f"{REMOTE_WORK_DIR}/{idx:02d}_{out_path.name}",
                "remote_rgba": f"{REMOTE_WORK_DIR}/{idx:02d}_{out_path.stem}.rgba.png",
                "remote_textured": f"{REMOTE_WORK_DIR}/{idx:02d}_{out_path.stem}_textured.glb",
                "local_views": local_views,
                "remote_views": remote_views,
                "steps": int(item.get("steps", args.steps)),
                "octree": int(item.get("octree", args.octree)),
                "seed": int(item.get("seed", args.seed)),
                "no_rembg": bool(item.get("no_rembg", args.no_rembg)),
                "paint": bool(item.get("paint", args.paint)),
            })
    else:
        if not args.input or not args.output:
            raise ValueError("Provide either --manifest <jobs.json> OR both --input and --output.")
        in_path = Path(args.input).resolve()
        out_path = Path(args.output).resolve()
        if not in_path.exists():
            raise FileNotFoundError(f"Input image not found: {in_path}")
        local_extra, remote_extra = _collect_extra_views(
            1, {"back": args.back, "left": args.left, "right": args.right}
        )
        local_views = {"front": str(in_path), **local_extra} if local_extra else {}
        remote_views = {
            "front": f"{REMOTE_WORK_DIR}/01_{in_path.name}",
            **remote_extra,
        } if remote_extra else {}
        jobs.append({
            "index": 1,
            "name": out_path.stem,
            "local_input": str(in_path),
            "local_output": str(out_path),
            "local_rgba": str(out_path.with_suffix(".rgba.png")),
            "local_textured": str(out_path.with_name(f"{out_path.stem}_textured.glb")),
            "remote_input": f"{REMOTE_WORK_DIR}/01_{in_path.name}",
            "remote_output": f"{REMOTE_WORK_DIR}/01_{out_path.name}",
            "remote_rgba": f"{REMOTE_WORK_DIR}/01_{out_path.stem}.rgba.png",
            "remote_textured": f"{REMOTE_WORK_DIR}/01_{out_path.stem}_textured.glb",
            "local_views": local_views,
            "remote_views": remote_views,
            "steps": args.steps,
            "octree": args.octree,
            "seed": args.seed,
            "no_rembg": args.no_rembg,
            "paint": args.paint,
        })
    return jobs


def main() -> int:
    parser = argparse.ArgumentParser(description="Offload Hunyuan3D-2 generation to Google Colab with auto-stop.")
    parser.add_argument("--input", help="Single input concept image path (front view in multi-view mode)")
    parser.add_argument("--back", help="Optional back view image path (enables Hunyuan3D-2mv multi-view mode)")
    parser.add_argument("--left", help="Optional left side view image path (enables Hunyuan3D-2mv multi-view mode)")
    parser.add_argument("--right", help="Optional right side view image path (enables Hunyuan3D-2mv multi-view mode)")
    parser.add_argument("--multiview", action="store_true", help="Force tencent/Hunyuan3D-2mv pipeline")
    parser.add_argument("--output", help="Single output .glb path")
    parser.add_argument("--manifest", help="Batch JSON manifest of jobs (shares one VM & model load)")
    parser.add_argument("--gpu", default="auto", choices=["auto", "T4", "L4", "G4", "A100", "H100"],
                        help="Default: try A100, L4, then high-RAM T4")
    parser.add_argument("--steps", type=int, default=35, help="Diffusion steps (default: 35)")
    parser.add_argument("--octree", type=int, default=384, help="Marching cubes octree resolution (default: 384)")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed (default: 42)")
    parser.add_argument("--no-rembg", action="store_true", help="Skip background removal (if input is already RGBA cutout)")
    parser.add_argument("--paint", action="store_true", help="Also run native CUDA Hunyuan3D-2 texture painting on Colab")
    parser.add_argument("--session", help="Explicit Colab session name (default: auto-generated)")
    parser.add_argument("--timeout", type=float, default=600.0, help="Idle output timeout in seconds for colab exec (default: 600)")
    parser.add_argument("--keep", action="store_true", help="Keep session alive after completion (WARNING: burns compute units!)")
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs and print plan without starting a Colab VM")
    args = parser.parse_args()

    if not WORKER_SCRIPT.exists():
        print(f"ERROR: Missing worker script: {WORKER_SCRIPT}", file=sys.stderr)
        return 1

    jobs = build_jobs(args)
    session = args.session or f"hy3d-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    need_paint = any(j["paint"] for j in jobs)
    use_multiview = args.multiview or any(bool(j.get("local_views")) for j in jobs)
    model_id = "tencent/Hunyuan3D-2mv" if use_multiview else "tencent/Hunyuan3D-2"
    subfolder = "hunyuan3d-dit-v2-mv" if use_multiview else "hunyuan3d-dit-v2-0"

    print(
        f"[local] Session: {session} | GPU: {args.gpu} | Model: {model_id}/{subfolder} | "
        f"Jobs: {len(jobs)} | Paint: {need_paint} | Auto-stop: {not args.keep}"
    )
    for j in jobs:
        views_label = f" views={list(j['local_views'].keys())}" if j.get("local_views") else ""
        print(f"  - {j['name']}: {j['local_input']}{views_label} -> {j['local_output']} (steps={j['steps']}, octree={j['octree']}, paint={j['paint']})")

    if args.dry_run:
        print("[local] Dry run complete — no Colab VM allocated.")
        return 0

    show_usage("before")
    t_start = time.time()
    session_created = False

    try:
        # 1. Allocate GPU session
        devices = ["A100", "L4", "T4"] if args.gpu == "auto" else [args.gpu]
        for gpu in devices:
            candidate = f"{session}-{uuid.uuid4().hex[:8]}"
            try:
                session_created = try_allocate(candidate, gpu)
            finally:
                if not session_created:
                    run_colab(["stop", "-s", candidate], check=False)
            if session_created:
                session = candidate
                break
        if not session_created:
            raise RuntimeError("No requested Colab accelerator could be allocated.")

        # 2. Ensure remote work dir exists & upload inputs
        run_colab(["exec", "-s", session, "--timeout", "120", "--env", f"DIR={REMOTE_WORK_DIR}", "-f", _write_mkdir_script()])
        for j in jobs:
            run_colab(["upload", "-s", session, j["local_input"], j["remote_input"]])
            for view, lpath in j.get("local_views", {}).items():
                if view != "front":
                    run_colab(["upload", "-s", session, lpath, j["remote_views"][view]])

        # 3. Upload job manifest JSON
        payload = {"jobs": jobs, "model": model_id, "subfolder": subfolder}
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tmp:
            json.dump(payload, tmp, indent=2)
            tmp_manifest = Path(tmp.name)
        try:
            run_colab(["upload", "-s", session, str(tmp_manifest), REMOTE_JOB_JSON])
        finally:
            tmp_manifest.unlink(missing_ok=True)

        # 4. Run remote worker on the Colab GPU
        run_colab([
            "exec",
            "-s", session,
            "--timeout", str(args.timeout),
            "--env", f"HUNYUAN_JOB_JSON={REMOTE_JOB_JSON}",
            "-f", str(WORKER_SCRIPT),
        ])

        # 5. Download results JSON and all generated artifacts
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tmp:
            tmp_results = Path(tmp.name)
        try:
            run_colab(["download", "-s", session, REMOTE_RESULTS_JSON, str(tmp_results)])
            results = json.loads(tmp_results.read_text(encoding="utf-8")).get("results", [])
        finally:
            tmp_results.unlink(missing_ok=True)

        for j, res in zip(jobs, results):
            out_glb = Path(j["local_output"])
            out_glb.parent.mkdir(parents=True, exist_ok=True)
            run_colab(["download", "-s", session, res["remote_output"], str(out_glb)])
            if res.get("remote_rgba"):
                run_colab(["download", "-s", session, res["remote_rgba"], j["local_rgba"]])
            if res.get("remote_textured"):
                run_colab(["download", "-s", session, res["remote_textured"], j["local_textured"]])

        elapsed = time.time() - t_start
        print(f"\n[local] Success! Downloaded {len(results)} asset(s) in {elapsed:.1f}s.", flush=True)
        return 0

    except KeyboardInterrupt:
        print("\n[local] Interrupted by user — cleaning up Colab session...", file=sys.stderr, flush=True)
        return 130
    finally:
        if session_created:
            if args.keep:
                print(f"[local] WARNING: --keep set. Session '{session}' is STILL RUNNING and burning compute units!", flush=True)
                print(f"[local] Stop it later with: colab stop -s {session}", flush=True)
            else:
                print(f"[local] Stopping Colab session '{session}' to protect compute units...", flush=True)
                run_colab(["stop", "-s", session], check=False)
                show_usage("after")


def _write_mkdir_script() -> str:
    path = Path(tempfile.gettempdir()) / "hy3d_colab_mkdir.py"
    path.write_text(
        "import os, pathlib\n"
        "pathlib.Path(os.environ['DIR']).mkdir(parents=True, exist_ok=True)\n"
        "print('Ready:', os.environ['DIR'])\n",
        encoding="utf-8",
    )
    return str(path)


if __name__ == "__main__":
    raise SystemExit(main())
