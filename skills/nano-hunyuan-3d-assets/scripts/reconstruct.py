"""Prepare approved views and reconstruct resumable Hunyuan3D-2mv candidates."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import uuid

from modular_plush import prepare_3view_inputs

VIEWS = ("front", "side_left", "back")
REMOTE = "/content/hunyuan_plush"
WORKER = Path(__file__).with_name("reconstruct_worker.py")


def workspace(species, project):
    if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", species):
        raise ValueError(f"Invalid species ID: {species}")
    return project / "target/species_v10" / species


def valid_glb(path):
    if not path.is_file() or path.stat().st_size <= 20:
        return False
    with path.open("rb") as stream:
        magic, version, length = struct.unpack("<4sII", stream.read(12))
    return magic == b"glTF" and version == 2 and length == path.stat().st_size


def prepare(species, candidates, octree, chunks, refs, work):
    from PIL import Image

    views = [refs / f"{view}.png" for view in VIEWS]
    for path in views:
        with Image.open(path) as image:
            if image.size != (1024, 1024):
                raise ValueError(f"{path} must be a 1024x1024 aligned view")
    plan = {
        "views": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in views},
        "worker": hashlib.sha256(WORKER.read_bytes()).hexdigest(),
        "octree": octree,
        "chunks": chunks,
    }
    work.mkdir(parents=True, exist_ok=True)
    receipt = work / "reconstruction.json"
    jobs = {str(seed): steps for seed, steps in candidates}
    if receipt.exists():
        prior = json.loads(receipt.read_text(encoding="utf-8"))
        prior_jobs = prior.pop("jobs")
        if prior != plan or any(seed in prior_jobs and prior_jobs[seed] != steps for seed, steps in jobs.items()):
            raise ValueError(f"Existing plan differs. Archive {work} before changing its inputs or recipe.")
        jobs = prior_jobs | jobs
    elif any((work / "raw").glob(f"{species}-*.glb")):
        raise ValueError(f"Archive the raw files in {work} before starting a managed run.")
    prepare_3view_inputs(*map(str, views), str(work / "inputs"))
    (work / "raw").mkdir(exist_ok=True)
    receipt.write_text(json.dumps({**plan, "jobs": jobs}, indent=2) + "\n", encoding="utf-8")
    return work


def colab(*args, capture=False, check=True, timeout=None, env=None):
    print("[colab]", *args, flush=True)
    result = subprocess.run(
        ["colab", *map(str, args)], check=check, text=True, capture_output=capture,
        timeout=timeout, env=env, encoding="utf-8", errors="replace",
    )
    if capture:
        print(result.stdout + result.stderr, end="", flush=True)
    return result


def _list_server_endpoints():
    result = colab("sessions", check=False, capture=True, timeout=30)
    endpoints = set()
    output = f"{result.stdout or ''}\n{result.stderr or ''}"
    for line in output.splitlines():
        m = re.match(r"^\s*\[[^\]]+\]\s+(\S+)\s+\|", line)
        if m:
            endpoints.add(m.group(1))
    return endpoints


def try_allocate(session, gpu):
    env = dict(os.environ)
    env.setdefault("COLAB_CLI_ASSIGN_RETRIES", "2")
    env.setdefault("COLAB_CLI_RETRY_BACKOFF", "5")
    env.setdefault("COLAB_CLI_REQUEST_TIMEOUT", "75")
    options = ["--high-mem"] if gpu == "T4" else []
    before_endpoints = _list_server_endpoints()
    try:
        result = colab("new", "-s", session, "--gpu", gpu, *options,
                       check=False, capture=True, env=env, timeout=300)
    except subprocess.TimeoutExpired:
        print(f"{gpu} allocation did not finish in 300 seconds.")
        for ep in sorted(_list_server_endpoints() - before_endpoints):
            colab("stop", "-s", ep, check=False, timeout=30)
        return False
    if result.returncode == 0:
        return True
    combined = f"{result.stdout or ''}\n{result.stderr or ''}"
    if re.search(r"HTTP (502|503|504)\b|timed out", combined, re.IGNORECASE):
        return False
    raise RuntimeError(f"{gpu} allocation failed. See CLI output above.")


def reconstruct(species, work, candidates, devices, octree, chunks):
    pending = [(seed, steps) for seed, steps in candidates
               if not valid_glb(work / "raw" / f"{species}-{seed}.glb")]
    if not pending:
        print("All requested candidates already exist.")
        return
    config = work / "pending.json"
    config.write_text(json.dumps({"jobs": pending, "octree": octree, "chunks": chunks}), encoding="utf-8")
    setup = work / "create_remote_folder.py"
    setup.write_text(f"from pathlib import Path\nPath('{REMOTE}').mkdir(exist_ok=True)\n", encoding="utf-8")
    colab("usage")
    for gpu in devices:
        session = f"hunyuan-{species[:24]}-{uuid.uuid4().hex[:10]}"
        # Repeated silent allocation retries previously looked like a hung CLI.
        allocated = worker_started = False
        try:
            allocated = try_allocate(session, gpu)
            if not allocated:
                continue
            colab("exec", "-s", session, "--timeout", "90", "-f", setup)
            for view in VIEWS:
                colab("upload", "-s", session, work / "inputs" / f"hero_{view}_rgba.png", f"{REMOTE}/{view}.png")
            colab("upload", "-s", session, config, f"{REMOTE}/jobs.json")
            worker_started = True
            worker = colab("exec", "-s", session, "--timeout", "1800", "-f", WORKER, check=False)
            if worker.returncode:
                raise RuntimeError("Reconstruction failed. Completed candidates will be recovered before shutdown.")
        finally:
            try:
                if worker_started:
                    for seed, _ in pending:
                        output = work / "raw" / f"{species}-{seed}.glb"
                        partial = output.with_suffix(".partial")
                        downloaded = colab("download", "-s", session, f"{REMOTE}/{seed}.glb", partial, check=False)
                        if downloaded.returncode == 0 and valid_glb(partial):
                            partial.replace(output)
                    colab("download", "-s", session, f"{REMOTE}/provenance.json",
                          work / f"{session}.json", check=False)
            finally:
                stopped = colab("stop", "-s", session, check=False, timeout=90)
                colab("sessions", check=False, timeout=45)
                colab("usage", check=False, timeout=45)
                if allocated and stopped.returncode:
                    raise RuntimeError(f"Colab could not confirm shutdown of {session}. Check before allocating another runtime.")
        if not all(valid_glb(work / "raw" / f"{species}-{seed}.glb") for seed, _ in pending):
            raise RuntimeError("Some downloads failed. Rerun the same plan to fill missing candidates.")
        return
    raise RuntimeError("No requested Colab accelerator could be allocated.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("species")
    parser.add_argument("--project", type=Path, default=Path.cwd())
    parser.add_argument("--refs", type=Path, help="Override the folder of aligned PNG input panels.")
    parser.add_argument("--work", type=Path, help="Override the output and checkpoint folder.")
    parser.add_argument("--gpu", choices=["auto", "A100", "L4", "T4"], default="auto")
    parser.add_argument("--candidate", action="append", metavar="SEED:STEPS")
    parser.add_argument("--octree", type=int, choices=[384, 512], default=512)
    parser.add_argument("--chunks", type=int, default=4000)
    parser.add_argument("--prepare-only", action="store_true", help="Validate and preprocess locally. No Colab calls.")
    args = parser.parse_args()
    try:
        candidates = [tuple(map(int, item.split(":"))) for item in (args.candidate or ["42:45", "137:60", "819:60"])]
        if (any(seed < 0 or steps <= 0 for seed, steps in candidates)
                or len(dict(candidates)) != len(candidates) or args.chunks <= 0):
            raise ValueError
    except ValueError:
        parser.error("Use unique nonnegative seeds and positive counts, e.g. --candidate 137:60")
    project = args.project.resolve()
    default_work = workspace(args.species, project)
    work = (args.work or default_work).resolve()
    refs = (args.refs or project / "assets/pals" / args.species / "references").resolve()
    prepare(args.species, candidates, args.octree, args.chunks, refs, work)
    if not args.prepare_only:
        devices = ["A100", "L4", "T4"] if args.gpu == "auto" else [args.gpu]
        reconstruct(args.species, work, candidates, devices, args.octree, args.chunks)


if __name__ == "__main__":
    main()
