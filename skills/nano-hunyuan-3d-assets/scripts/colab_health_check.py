"""Quick health check for Google Colab GPU availability via `colab` CLI.

Checks account connectivity/credits (`colab usage`) and probes each requested GPU tier
(default: L4, A100). Any VM that successfully allocates is STOPPED immediately in a
`finally:` block so compute units are not left burning.

Examples:
  # Check L4 and A100 (default)
  uv run --no-project python colab_health_check.py

  # Also include T4
  uv run --no-project python colab_health_check.py --gpus L4 A100 T4

  # Check auth/usage only without attempting GPU allocation
  uv run --no-project python colab_health_check.py --dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime


def run_colab(
    args: list[str],
    timeout: float | None = 30.0,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["colab", *args],
        text=True,
        capture_output=True,
        timeout=timeout,
        env=env,
    )


def list_server_endpoints() -> set[str]:
    """Return active server endpoint IDs reported by `colab sessions`."""
    try:
        proc = run_colab(["sessions"], timeout=30.0)
    except Exception:
        return set()
    endpoints: set[str] = set()
    for line in (proc.stdout + "\n" + proc.stderr).splitlines():
        m = re.match(r"^\s*\[[^\]]+\]\s+(\S+)\s+\|", line)
        if m:
            endpoints.add(m.group(1))
    return endpoints


def classify_error(output: str) -> str:
    low = output.lower()
    if "412" in low or "precondition failed" in low or "too many active sessions" in low:
        return "HTTP 412 (precondition failed / active session or capacity limit)"
    if "503" in low or "service unavailable" in low:
        return "HTTP 503 (backend unavailable / no pool capacity)"
    if "502" in low or "504" in low:
        return "HTTP 502/504 (gateway/backend timeout)"
    if "429" in low or "too many requests" in low:
        return "HTTP 429 (rate limited)"
    if "401" in low or "403" in low or "unauthorized" in low:
        return "Auth/entitlement error (401/403)"
    if "quota" in low or "limit" in low:
        return "Quota/limit reached"
    if "timed out" in low:
        return "Allocation request timed out"
    if "not available" in low or "cannot connect" in low or "unavailable" in low:
        return "Unavailable"
    for line in output.splitlines():
        line = line.strip()
        if line and not line.startswith("[colab] Creating session"):
            return line[:100]
    for line in output.splitlines():
        line = line.strip()
        if line:
            return line[:100]
    return "Unknown failure"


def check_usage() -> dict:
    proc = run_colab(["usage"], timeout=30.0)
    raw = (proc.stdout + "\n" + proc.stderr).strip()
    info: dict = {"ok": proc.returncode == 0, "raw": raw}
    for line in raw.splitlines():
        if line.startswith("Current balance:"):
            info["balance"] = line.split(":", 1)[1].strip()
        elif line.startswith("Usage rate:"):
            info["rate"] = line.split(":", 1)[1].strip()
        elif line.startswith("Active assignments:"):
            info["active"] = line.split(":", 1)[1].strip()
    return info


def probe_gpu(
    gpu: str,
    timeout: float,
    retries: int = 1,
    request_timeout: float = 60.0,
    retry_backoff: float = 5.0,
) -> dict:
    session = f"probe-{gpu.lower()}-{datetime.now().strftime('%H%M%S')}"
    t0 = time.time()
    result = {
        "gpu": gpu,
        "status": "UNKNOWN",
        "seconds": 0.0,
        "details": "",
        "session": session,
    }
    env = dict(os.environ)
    env.setdefault("COLAB_CLI_ASSIGN_RETRIES", str(retries))
    env.setdefault("COLAB_CLI_RETRY_BACKOFF", str(retry_backoff))
    env.setdefault("COLAB_CLI_REQUEST_TIMEOUT", str(request_timeout))
    before_endpoints = list_server_endpoints()
    allocated = False
    timed_out = False
    try:
        proc = run_colab(["new", "-s", session, "--gpu", gpu], timeout=timeout, env=env)
        elapsed = time.time() - t0
        combined = (proc.stdout + "\n" + proc.stderr).strip()
        result["seconds"] = round(elapsed, 1)
        if proc.returncode == 0:
            allocated = True
            result["status"] = "AVAILABLE"
            result["details"] = "Allocated and stopped cleanly"
        else:
            result["status"] = "UNAVAILABLE"
            result["details"] = classify_error(combined)
    except subprocess.TimeoutExpired as exc:
        elapsed = time.time() - t0
        result["seconds"] = round(elapsed, 1)
        out = ""
        if exc.stdout:
            out += exc.stdout if isinstance(exc.stdout, str) else exc.stdout.decode(errors="replace")
        if exc.stderr:
            out += "\n" + (exc.stderr if isinstance(exc.stderr, str) else exc.stderr.decode(errors="replace"))
        result["status"] = "TIMEOUT"
        result["details"] = f"Timed out after {timeout:.0f}s ({classify_error(out)})"
        allocated = True
        timed_out = True
    except Exception as exc:
        result["seconds"] = round(time.time() - t0, 1)
        result["status"] = "ERROR"
        result["details"] = str(exc)[:120]
    finally:
        if allocated:
            try:
                run_colab(["stop", "-s", session], timeout=30.0)
            except Exception:
                pass
        if timed_out:
            # If the subprocess was killed while POST /tun/m/assign was in flight,
            # the server may finish assigning an orphaned `[?]` endpoint without a
            # local session name. Re-check and stop any newly created endpoint.
            for ep in sorted(list_server_endpoints() - before_endpoints):
                try:
                    run_colab(["stop", "-s", ep], timeout=30.0)
                except Exception:
                    pass
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description="Check Google Colab GPU availability (auto-stops immediately).")
    parser.add_argument(
        "--gpus",
        nargs="+",
        default=["A100", "L4", "T4"],
        help="GPU tiers to probe (default: A100 L4 T4). Supported: T4 L4 G4 A100 H100",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=180.0,
        help="Max seconds to wait per GPU probe before timing out (default: 180)",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=1,
        help="Colab CLI assignment retries per GPU probe (default: 1; 2 total attempts)",
    )
    parser.add_argument(
        "--request-timeout",
        type=float,
        default=60.0,
        help="Per-request HTTP timeout in seconds for COLAB_CLI_REQUEST_TIMEOUT (default: 60)",
    )
    parser.add_argument("--dry-run", action="store_true", help="Only check auth/usage; do not allocate any GPU")
    parser.add_argument("--json", action="store_true", help="Output JSON instead of a table")
    args = parser.parse_args()

    usage_before = check_usage()
    if not usage_before["ok"]:
        if args.json:
            print(json.dumps({"usage_before": usage_before, "results": []}, indent=2))
        else:
            print("ERROR: `colab usage` failed — check auth or network:", file=sys.stderr)
            print(usage_before["raw"], file=sys.stderr)
        return 1

    if not args.json:
        print(
            f"Colab API OK | Balance: {usage_before.get('balance', '?')} | "
            f"Rate: {usage_before.get('rate', '?')} | Active: {usage_before.get('active', '?')}",
            flush=True,
        )

    if args.dry_run:
        if args.json:
            print(json.dumps({"usage_before": usage_before, "results": [], "dry_run": True}, indent=2))
        else:
            print(f"Dry run complete — would probe: {', '.join(g.upper() for g in args.gpus)}")
        return 0

    results = []
    for gpu in args.gpus:
        gpu_up = gpu.upper()
        if not args.json:
            print(
                f"Probing {gpu_up} (retries {args.retries}, request-timeout {args.request_timeout:.0f}s, max {args.timeout:.0f}s)...",
                flush=True,
            )
        res = probe_gpu(
            gpu_up,
            timeout=args.timeout,
            retries=args.retries,
            request_timeout=args.request_timeout,
        )
        results.append(res)
        if not args.json:
            print(f"  -> {res['status']} ({res['seconds']}s): {res['details']}", flush=True)

    # Confirm no leftover active sessions remain from our probes.
    usage_after = check_usage()

    if args.json:
        print(json.dumps({"usage_before": usage_before, "results": results, "usage_after": usage_after}, indent=2))
    else:
        print("\nSummary:")
        print(f"{'GPU':<6} {'STATUS':<12} {'TIME':<8} DETAILS")
        print("-" * 72)
        for r in results:
            print(f"{r['gpu']:<6} {r['status']:<12} {str(r['seconds']) + 's':<8} {r['details']}")
        print(
            f"\nAfter check -> Balance: {usage_after.get('balance', '?')} | "
            f"Rate: {usage_after.get('rate', '?')} | Active: {usage_after.get('active', '?')}"
        )

    return 0 if any(r["status"] == "AVAILABLE" for r in results) else 2


if __name__ == "__main__":
    raise SystemExit(main())
