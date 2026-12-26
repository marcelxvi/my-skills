#!/usr/bin/env python3
"""Analyze local Antigravity App and agy CLI token usage, caching, and quota burn.

Reads local Antigravity data under ~/.gemini/antigravity and ~/.gemini/antigravity-cli
using Python standard library only. Optionally queries `agy usage --json` when --quota
is specified.
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import os
import pathlib
import shutil
import sqlite3
import subprocess
import sys
from collections import defaultdict
from typing import Any


# ---------------------------------------------------------------------------
# Reference API pricing ($ per 1M tokens) for cost-equivalent estimation.
# Antigravity bills quota proportionally to token cost; these are reference
# equivalents modeled after public Gemini / Claude API tiers.
# Tuple: (input_per_1m, cache_read_per_1m, cache_write_per_1m, output_per_1m)
# ---------------------------------------------------------------------------
PRICING_TIERS: list[tuple[tuple[str, ...], tuple[float, float, float, float]]] = [
    # Claude Sonnet family (cache read 0.1x, cache write 1.25x)
    (("claude-sonnet", "claude sonnet"), (3.00, 0.30, 3.75, 15.00)),
    # Claude Opus family
    (("claude-opus", "claude opus"), (15.00, 1.50, 18.75, 75.00)),
    # Claude Haiku family
    (("claude-haiku", "claude haiku"), (0.80, 0.08, 1.00, 4.00)),
    # Gemini Neon / Orchestrator (Pro-tier)
    (("neon", "orchestrator"), (2.50, 0.25, 2.50, 15.00)),
    # Gemini Hydrogen / Carbon (mid-tier)
    (("hydrogen", "carbon"), (1.25, 0.125, 1.25, 10.00)),
    # Gemini Helium / Flash (fast/light-tier)
    (("helium", "flash"), (0.30, 0.03, 0.30, 2.50)),
]
DEFAULT_PRICING: tuple[float, float, float, float] = (1.25, 0.125, 1.25, 10.00)

# Display-name normalization for slugs seen in transcript.jsonl
SLUG_DISPLAY_MAP: dict[str, str] = {
    "claude-sonnet-5-5-medium": "Claude Sonnet 5.5 (Medium)",
    "claude-opus-5-5-high": "Claude Opus 5.5 (High)",
    "gemini-4-neon-xhigh": "Gemini 4 Neon (XHigh)",
    "gemini-4-neon-high": "Gemini 4 Neon (High)",
    "gemini-4-neon-medium": "Gemini 4 Neon (Medium)",
    "gemini-4-neon-low": "Gemini 4 Neon (Low)",
    "gemini-4-hydrogen-high": "Gemini 4 Hydrogen (High)",
    "gemini-4-hydrogen-tiered-high": "Gemini 4 Hydrogen (High)",
    "gemini-4-hydrogen-medium": "Gemini 4 Hydrogen (Medium)",
    "gemini-4-hydrogen-low": "Gemini 4 Hydrogen (Low)",
    "gemini-helium-high": "Gemini Helium (High)",
    "gemini-helium-medium": "Gemini Helium (Medium)",
    "gemini-helium-low": "Gemini Helium (Low)",
    "gemini-flash-worker-agy": "Gemini Flash Worker",
    "gemini-pro-orchestrator-neon": "Orchestrator (Neon)",
}


def get_pricing(model_name: str) -> tuple[float, float, float, float]:
    lower = model_name.lower()
    for patterns, rates in PRICING_TIERS:
        if any(p in lower for p in patterns):
            return rates
    return DEFAULT_PRICING


def is_claude_model(model_name: str) -> bool:
    return "claude" in model_name.lower()


def normalize_model_name(raw_name: str) -> str:
    if not raw_name:
        return "Unknown Model"
    key = raw_name.strip()
    if key in SLUG_DISPLAY_MAP:
        return SLUG_DISPLAY_MAP[key]
    return key


# ---------------------------------------------------------------------------
# Minimal protobuf wire-format decoder (stdlib only) for conversations/*.db
# gen_metadata.data blobs.
# Verified field map for gen_metadata.data:
#   f1 (msg):
#     f4 (msg) usage:
#       f1 (varint): model_enum
#       f2 (varint): input_tokens (uncached new input)
#       f3 (varint): output_tokens (total output = thinking + visible)
#       f4 (varint): cache_write_tokens (if ever populated)
#       f5 (varint): cache_read_tokens
#       f9 (varint): thinking_tokens
#       f10 (varint): visible_output_tokens
#     f19 (str): model_slug
#     f20 (repeated map entry): {f1: key, f2: value} (trajectory_source, etc.)
#     f21 (str): model_display_name
# ---------------------------------------------------------------------------
def _read_varint(buf: bytes, pos: int) -> tuple[int, int]:
    val = 0
    shift = 0
    n = len(buf)
    while pos < n:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7
    raise ValueError("truncated varint")


def _iter_proto_fields(buf: bytes):
    pos = 0
    n = len(buf)
    while pos < n:
        tag, pos = _read_varint(buf, pos)
        field_num = tag >> 3
        wire_type = tag & 7
        if wire_type == 0:
            val, pos = _read_varint(buf, pos)
            yield field_num, 0, val
        elif wire_type == 1:
            if pos + 8 > n:
                break
            yield field_num, 1, buf[pos : pos + 8]
            pos += 8
        elif wire_type == 2:
            length, pos = _read_varint(buf, pos)
            if pos + length > n:
                break
            yield field_num, 2, buf[pos : pos + length]
            pos += length
        elif wire_type == 5:
            if pos + 4 > n:
                break
            yield field_num, 5, buf[pos : pos + 4]
            pos += 4
        else:
            break


def parse_gen_metadata_blob(blob: bytes) -> dict[str, Any] | None:
    """Extract usage and model metadata from a gen_metadata protobuf blob."""
    if not blob:
        return None
    f1_bytes: bytes | None = None
    try:
        for fnum, wtype, val in _iter_proto_fields(blob):
            if fnum == 1 and wtype == 2:
                f1_bytes = val
                break
    except ValueError:
        return None

    if not f1_bytes:
        return None

    usage_bytes: bytes | None = None
    model_slug = ""
    model_display = ""
    meta_kv: dict[str, str] = {}

    try:
        for fnum, wtype, val in _iter_proto_fields(f1_bytes):
            if fnum == 4 and wtype == 2:
                usage_bytes = val
            elif fnum == 19 and wtype == 2:
                model_slug = val.decode("utf-8", errors="replace")
            elif fnum == 21 and wtype == 2:
                model_display = val.decode("utf-8", errors="replace")
            elif fnum == 20 and wtype == 2:
                k = ""
                v = ""
                for kf, kw, kv in _iter_proto_fields(val):
                    if kf == 1 and kw == 2:
                        k = kv.decode("utf-8", errors="replace")
                    elif kf == 2 and kw == 2:
                        v = kv.decode("utf-8", errors="replace")
                if k:
                    meta_kv[k] = v
    except ValueError:
        return None

    if not usage_bytes:
        return None

    input_tokens = 0
    output_tokens = 0
    cache_write_tokens = 0
    cache_read_tokens = 0
    thinking_tokens = 0
    visible_output_tokens = 0

    try:
        for fnum, wtype, val in _iter_proto_fields(usage_bytes):
            if wtype != 0:
                continue
            if fnum == 2:
                input_tokens = int(val)
            elif fnum == 3:
                output_tokens = int(val)
            elif fnum == 4:
                cache_write_tokens = int(val)
            elif fnum == 5:
                cache_read_tokens = int(val)
            elif fnum == 9:
                thinking_tokens = int(val)
            elif fnum == 10:
                visible_output_tokens = int(val)
    except ValueError:
        return None

    if output_tokens == 0 and (thinking_tokens or visible_output_tokens):
        output_tokens = thinking_tokens + visible_output_tokens

    model_name = normalize_model_name(model_display or model_slug)
    return {
        "model": model_name,
        "model_slug": model_slug,
        "input_tokens": input_tokens,
        "cache_read_tokens": cache_read_tokens,
        "cache_write_tokens": cache_write_tokens,
        "output_tokens": output_tokens,
        "thinking_tokens": thinking_tokens,
        "visible_output_tokens": visible_output_tokens or max(0, output_tokens - thinking_tokens),
        "trajectory_source": meta_kv.get("trajectory_source", ""),
    }


# ---------------------------------------------------------------------------
# Timestamp parsing helpers
# ---------------------------------------------------------------------------
def parse_timestamp(ts_str: str | None) -> dt.datetime | None:
    if not ts_str:
        return None
    s = ts_str.strip()
    if not s or s.startswith("0001-01-01"):
        return None
    # Normalize trailing Z and fractional seconds > 6 digits (nanoseconds from Go)
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    if " " in s and "T" not in s:
        s = s.replace(" ", "T", 1)
    # Truncate sub-microsecond digits if present
    dot_idx = s.find(".")
    if dot_idx != -1:
        # Find timezone offset start (+ or - after dot)
        tz_idx = len(s)
        for sign in ("+", "-"):
            idx = s.find(sign, dot_idx)
            if idx != -1 and idx < tz_idx:
                tz_idx = idx
        frac = s[dot_idx + 1 : tz_idx]
        if len(frac) > 6:
            s = s[: dot_idx + 1] + frac[:6] + s[tz_idx:]
    try:
        parsed = dt.datetime.fromisoformat(s)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=dt.timezone.utc)
        return parsed.astimezone(dt.timezone.utc)
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------
@dataclasses.dataclass
class CallRecord:
    source: str  # "app" or "agy"
    session_id: str
    model: str
    timestamp: dt.datetime | None
    input_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    output_tokens: int
    thinking_tokens: int
    is_cold_call: bool = False
    is_mid_session_reset: bool = False


@dataclasses.dataclass
class BucketStats:
    calls: int = 0
    sessions: set[str] = dataclasses.field(default_factory=set)
    input_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    cold_calls: int = 0
    cold_fill_tokens: int = 0
    mid_session_resets: int = 0
    mid_session_reset_tokens: int = 0
    est_cost_input: float = 0.0
    est_cost_cache_read: float = 0.0
    est_cost_cache_write: float = 0.0
    est_cost_output: float = 0.0
    est_cost_no_cache: float = 0.0

    def add(self, rec: CallRecord) -> None:
        self.calls += 1
        self.sessions.add(f"{rec.source}:{rec.session_id}")
        self.input_tokens += rec.input_tokens
        self.cache_read_tokens += rec.cache_read_tokens
        self.cache_write_tokens += rec.cache_write_tokens
        self.output_tokens += rec.output_tokens
        self.thinking_tokens += rec.thinking_tokens

        if rec.is_cold_call:
            self.cold_calls += 1
            self.cold_fill_tokens += rec.input_tokens
        if rec.is_mid_session_reset:
            self.mid_session_resets += 1
            self.mid_session_reset_tokens += rec.input_tokens

        in_rate, cr_rate, cw_rate, out_rate = get_pricing(rec.model)
        m = 1_000_000.0
        self.est_cost_input += (rec.input_tokens / m) * in_rate
        self.est_cost_cache_read += (rec.cache_read_tokens / m) * cr_rate
        self.est_cost_cache_write += (rec.cache_write_tokens / m) * cw_rate
        self.est_cost_output += (rec.output_tokens / m) * out_rate
        # Without caching, all cache_read + cache_write + input_tokens would be billed at base input rate
        total_prompt = rec.input_tokens + rec.cache_read_tokens + rec.cache_write_tokens
        self.est_cost_no_cache += (total_prompt / m) * in_rate + (rec.output_tokens / m) * out_rate

    @property
    def total_tokens(self) -> int:
        return (
            self.input_tokens
            + self.cache_read_tokens
            + self.cache_write_tokens
            + self.output_tokens
        )

    @property
    def total_prompt_tokens(self) -> int:
        return self.input_tokens + self.cache_read_tokens + self.cache_write_tokens

    @property
    def cache_hit_rate(self) -> float:
        denom = self.total_prompt_tokens
        return (self.cache_read_tokens / denom * 100.0) if denom > 0 else 0.0

    @property
    def est_cost_total(self) -> float:
        return (
            self.est_cost_input
            + self.est_cost_cache_read
            + self.est_cost_cache_write
            + self.est_cost_output
        )

    @property
    def est_cost_saved(self) -> float:
        return max(0.0, self.est_cost_no_cache - self.est_cost_total)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sessions": len(self.sessions),
            "llm_calls": self.calls,
            "total_tokens": self.total_tokens,
            "input_new_tokens": self.input_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "output_tokens": self.output_tokens,
            "thinking_tokens": self.thinking_tokens,
            "visible_output_tokens": max(0, self.output_tokens - self.thinking_tokens),
            "cache_hit_rate_pct": round(self.cache_hit_rate, 2),
            "cold_calls": self.cold_calls,
            "cold_fill_tokens": self.cold_fill_tokens,
            "mid_session_resets": self.mid_session_resets,
            "mid_session_reset_tokens": self.mid_session_reset_tokens,
            "est_api_cost_usd": round(self.est_cost_total, 4),
            "est_api_cost_breakdown_usd": {
                "input_new": round(self.est_cost_input, 4),
                "cache_read": round(self.est_cost_cache_read, 4),
                "cache_write": round(self.est_cost_cache_write, 4),
                "output": round(self.est_cost_output, 4),
            },
            "est_api_cost_without_cache_usd": round(self.est_cost_no_cache, 4),
            "est_api_cost_saved_usd": round(self.est_cost_saved, 4),
        }


# ---------------------------------------------------------------------------
# Log discovery & loading
# ---------------------------------------------------------------------------
def load_summaries(root: pathlib.Path) -> dict[str, dict[str, Any]]:
    """Read conversation_summaries.db for project URIs and fallback timestamps."""
    db_path = root / "conversation_summaries.db"
    result: dict[str, dict[str, Any]] = {}
    if not db_path.exists():
        return result
    try:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        cur = con.cursor()
        rows = cur.execute(
            "SELECT conversation_id, last_modified_time, workspace_uris, project_id, title "
            "FROM conversation_summaries"
        ).fetchall()
        for cid, lmt, uris_raw, proj_id, title in rows:
            projects: list[str] = []
            if uris_raw:
                try:
                    parsed = json.loads(uris_raw)
                    if isinstance(parsed, list):
                        projects = [str(u) for u in parsed if u]
                except json.JSONDecodeError:
                    pass
            if not projects and proj_id:
                projects = [str(proj_id)]
            result[cid] = {
                "last_modified": parse_timestamp(lmt),
                "projects": projects,
                "title": title or "",
            }
        con.close()
    except sqlite3.Error:
        pass
    return result


def load_transcript_calls(transcript_path: pathlib.Path) -> list[dict[str, Any]]:
    """Load PLANNER_RESPONSE entries from a transcript.jsonl file."""
    entries: list[dict[str, Any]] = []
    if not transcript_path.exists():
        return entries
    try:
        with transcript_path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if obj.get("type") != "PLANNER_RESPONSE":
                    continue
                cw = (
                    obj.get("cache_write_tokens")
                    or obj.get("cache_creation_tokens")
                    or obj.get("cache_creation_input_tokens")
                    or 0
                )
                entries.append(
                    {
                        "timestamp": parse_timestamp(obj.get("created_at")),
                        "model": normalize_model_name(obj.get("model") or ""),
                        "input_tokens": int(obj.get("input_tokens") or 0),
                        "cache_read_tokens": int(obj.get("cache_read_tokens") or 0),
                        "cache_write_tokens": int(cw),
                        "output_tokens": int(obj.get("output_tokens") or 0),
                        "thinking_tokens": int(obj.get("thinking_tokens") or 0),
                    }
                )
    except OSError:
        pass
    return entries


def load_conversation_db_calls(db_path: pathlib.Path) -> list[dict[str, Any]]:
    """Load LLM call usage records from conversations/<id>.db gen_metadata table."""
    calls: list[dict[str, Any]] = []
    try:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        for (blob,) in con.execute("SELECT data FROM gen_metadata ORDER BY idx"):
            parsed = parse_gen_metadata_blob(blob)
            if parsed is not None:
                calls.append(parsed)
        con.close()
    except sqlite3.Error:
        pass
    return calls


def collect_records(
    gemini_dir: pathlib.Path,
    source_filter: str,
    since_dt: dt.datetime | None,
) -> tuple[list[CallRecord], set[str], int]:
    """Collect CallRecords across selected sources and time window.

    Returns: (records, distinct_projects, transcript_count_in_window)
    """
    source_roots: list[tuple[str, pathlib.Path]] = []
    if source_filter in ("all", "app"):
        source_roots.append(("app", gemini_dir / "antigravity"))
    if source_filter in ("all", "agy"):
        source_roots.append(("agy", gemini_dir / "antigravity-cli"))

    records: list[CallRecord] = []
    projects: set[str] = set()
    transcripts_used: set[str] = set()

    for source_key, root in source_roots:
        if not root.exists():
            continue

        summaries = load_summaries(root)
        convs_dir = root / "conversations"
        brain_dir = root / "brain"

        db_map: dict[str, pathlib.Path] = {}
        if convs_dir.exists():
            for p in convs_dir.glob("*.db"):
                db_map[p.stem] = p

        transcript_map: dict[str, pathlib.Path] = {}
        if brain_dir.exists():
            for p in brain_dir.glob("*/.system_generated/logs/transcript.jsonl"):
                transcript_map[p.parent.parent.parent.name] = p

        all_cids = sorted(set(db_map.keys()) | set(transcript_map.keys()))

        for cid in all_cids:
            db_path = db_map.get(cid)
            tp_path = transcript_map.get(cid)
            summary = summaries.get(cid, {})
            fallback_ts = summary.get("last_modified")
            if fallback_ts is None:
                ref_path = db_path or tp_path
                if ref_path is not None:
                    try:
                        fallback_ts = dt.datetime.fromtimestamp(
                            ref_path.stat().st_mtime, tz=dt.timezone.utc
                        )
                    except OSError:
                        fallback_ts = None

            tp_calls = load_transcript_calls(tp_path) if tp_path else []
            db_calls = load_conversation_db_calls(db_path) if db_path else []

            session_calls: list[CallRecord] = []
            if db_calls:
                for i, dc in enumerate(db_calls):
                    ts = (
                        tp_calls[i]["timestamp"]
                        if i < len(tp_calls) and tp_calls[i]["timestamp"]
                        else fallback_ts
                    )
                    # Preserve explicit cache_write_tokens from transcript if db didn't have it
                    cw = dc["cache_write_tokens"]
                    if cw == 0 and i < len(tp_calls):
                        cw = tp_calls[i]["cache_write_tokens"]
                    session_calls.append(
                        CallRecord(
                            source=source_key,
                            session_id=cid,
                            model=dc["model"],
                            timestamp=ts,
                            input_tokens=dc["input_tokens"],
                            cache_read_tokens=dc["cache_read_tokens"],
                            cache_write_tokens=cw,
                            output_tokens=dc["output_tokens"],
                            thinking_tokens=dc["thinking_tokens"],
                        )
                    )
            elif tp_calls:
                for tc in tp_calls:
                    session_calls.append(
                        CallRecord(
                            source=source_key,
                            session_id=cid,
                            model=tc["model"],
                            timestamp=tc["timestamp"] or fallback_ts,
                            input_tokens=tc["input_tokens"],
                            cache_read_tokens=tc["cache_read_tokens"],
                            cache_write_tokens=tc["cache_write_tokens"],
                            output_tokens=tc["output_tokens"],
                            thinking_tokens=tc["thinking_tokens"],
                        )
                    )

            # Classify cold calls & mid-session cache resets within the full session
            # before applying time filter so reset detection stays accurate.
            for idx, rec in enumerate(session_calls):
                if rec.cache_read_tokens == 0 and rec.input_tokens > 0:
                    rec.is_cold_call = True
                    if idx > 0:
                        rec.is_mid_session_reset = True

            # Apply time window filter
            matched_any = False
            for rec in session_calls:
                if since_dt is not None:
                    if rec.timestamp is None or rec.timestamp < since_dt:
                        continue
                records.append(rec)
                matched_any = True

            if matched_any:
                if tp_path is not None:
                    transcripts_used.add(f"{source_key}:{cid}")
                for proj in summary.get("projects", []):
                    projects.add(proj)

    return records, projects, len(transcripts_used)


# ---------------------------------------------------------------------------
# Optional live quota via `agy usage --json`
# ---------------------------------------------------------------------------
def fetch_live_quota() -> dict[str, Any] | None:
    candidates: list[str] = []
    which_agy = shutil.which("agy")
    if which_agy:
        candidates.append(which_agy)
    home = pathlib.Path.home()
    for rel in (".gemini/bin/agy.exe", ".gemini/bin/agy"):
        p = home / rel
        if p.exists():
            candidates.append(str(p))

    for exe in candidates:
        try:
            proc = subprocess.run(
                [exe, "usage", "--json"],
                capture_output=True,
                text=True,
                timeout=15,
                check=False,
            )
            if proc.returncode != 0 or not proc.stdout.strip():
                continue
            # Find JSON object in stdout (handles shells/profiles that print banners)
            raw = proc.stdout.strip()
            start = raw.find("{")
            if start == -1:
                continue
            data = json.loads(raw[start:])
            cmd_data = data.get("command", {}).get("data", {})
            if cmd_data.get("groups"):
                return {
                    "status": data.get("status", "SUCCESS"),
                    "groups": cmd_data["groups"],
                }
        except (OSError, subprocess.SubprocessError, json.JSONDecodeError):
            continue
    return None


# ---------------------------------------------------------------------------
# Formatting & rendering
# ---------------------------------------------------------------------------
class Ansi:
    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled

    def _w(self, code: str, text: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.enabled else text

    def bold(self, s: str) -> str:
        return self._w("1", s)

    def dim(self, s: str) -> str:
        return self._w("2", s)

    def cyan(self, s: str) -> str:
        return self._w("36", s)

    def bold_cyan(self, s: str) -> str:
        return self._w("1;36", s)

    def green(self, s: str) -> str:
        return self._w("32", s)

    def bold_green(self, s: str) -> str:
        return self._w("1;32", s)

    def yellow(self, s: str) -> str:
        return self._w("33", s)

    def red(self, s: str) -> str:
        return self._w("31", s)

    def bold_red(self, s: str) -> str:
        return self._w("1;31", s)


def fmt_compact(n: int) -> str:
    if n >= 1_000_000_000:
        return f"{n / 1_000_000_000:.2f}B"
    if n >= 1_000_000:
        return f"{n / 1_000_000:.2f}M"
    if n >= 1_000:
        return f"{n / 1_000:.1f}K"
    return str(n)


def fmt_usd(val: float) -> str:
    return f"${val:,.2f}"


def hit_rate_rating(pct: float) -> tuple[str, str]:
    if pct >= 85.0:
        return "Excellent", "green"
    if pct >= 70.0:
        return "Good", "cyan"
    if pct >= 50.0:
        return "Fair", "yellow"
    return "Low", "red"


def render_bar(pct: float, width: int, c: Ansi) -> str:
    clamped = max(0.0, min(100.0, pct))
    filled = int(round(clamped / 100.0 * width))
    empty = width - filled
    _, color_name = hit_rate_rating(clamped)
    color_fn = getattr(c, color_name)
    return color_fn("█" * filled) + c.dim("░" * empty)


def build_burn_insights(
    overall: BucketStats,
    by_model: dict[str, BucketStats],
) -> list[dict[str, str]]:
    """Identify where cache-write volume, cold resets, or low hit rates drive quota burn."""
    insights: list[dict[str, str]] = []

    # 1. Models with low cache hit rate (< 70%) and meaningful volume (>= 5 calls or >= 50K prompt tokens)
    for model, st in sorted(by_model.items(), key=lambda kv: kv[1].est_cost_total, reverse=True):
        if st.calls >= 5 or st.total_prompt_tokens >= 50_000:
            if st.cache_hit_rate < 70.0:
                severity = "HIGH" if st.cache_hit_rate < 50.0 else "WARN"
                insights.append(
                    {
                        "severity": severity,
                        "model": model,
                        "message": (
                            f"{model}: low cache hit rate ({st.cache_hit_rate:.1f}%) across "
                            f"{st.calls:,} calls — {fmt_compact(st.input_tokens)} uncached input "
                            f"({fmt_usd(st.est_cost_input)} est. API)"
                        ),
                    }
                )

    # 2. Top 3 models with high mid-session cache reset volume (e.g., model switches or TTL expiry)
    reset_warnings = 0
    for model, st in sorted(
        by_model.items(), key=lambda kv: kv[1].mid_session_reset_tokens, reverse=True
    ):
        if st.mid_session_resets >= 3 and st.mid_session_reset_tokens >= 50_000:
            insights.append(
                {
                    "severity": "WARN",
                    "model": model,
                    "message": (
                        f"{model}: {st.mid_session_resets:,} mid-session cache resets re-sent "
                        f"{fmt_compact(st.mid_session_reset_tokens)} cold tokens (likely model "
                        f"switches or cache TTL expiry)"
                    ),
                }
            )
            reset_warnings += 1
            if reset_warnings >= 3:
                break

    # 3. Explicit cache-write overhead if logged, or Claude cold-write warning
    for model, st in sorted(by_model.items(), key=lambda kv: kv[1].cache_write_tokens, reverse=True):
        if st.cache_write_tokens > 0:
            cw_share = st.cache_write_tokens / max(1, st.total_prompt_tokens) * 100.0
            if cw_share >= 15.0:
                insights.append(
                    {
                        "severity": "WARN",
                        "model": model,
                        "message": (
                            f"{model}: cache writes are {cw_share:.1f}% of prompt tokens "
                            f"({fmt_compact(st.cache_write_tokens)}, {fmt_usd(st.est_cost_cache_write)} est. API)"
                        ),
                    }
                )
        elif is_claude_model(model) and st.cold_fill_tokens > 0:
            insights.append(
                {
                    "severity": "INFO",
                    "model": model,
                    "message": (
                        f"{model}: {fmt_compact(st.cold_fill_tokens)} cold-fill tokens across "
                        f"{st.cold_calls} cold calls (Claude charges 1.25x on cache creation; "
                        f"Antigravity logs do not separate cache_write_tokens yet)"
                    ),
                }
            )

    # 4. Top cost driver summary if overall is healthy
    if overall.calls > 0 and by_model:
        top_model, top_st = max(by_model.items(), key=lambda kv: kv[1].est_cost_total)
        share = (
            top_st.est_cost_total / overall.est_cost_total * 100.0
            if overall.est_cost_total > 0
            else 0.0
        )
        insights.append(
            {
                "severity": "INFO",
                "model": top_model,
                "message": (
                    f"Top quota driver: {top_model} accounts for {share:.1f}% of est. API cost "
                    f"({fmt_usd(top_st.est_cost_total)}, {top_st.cache_hit_rate:.1f}% cache hit)"
                ),
            }
        )

    return insights


def render_report(
    overall: BucketStats,
    by_source: dict[str, BucketStats],
    by_model: dict[str, BucketStats],
    project_count: int,
    transcript_count: int,
    window_label: str,
    source_label: str,
    insights: list[dict[str, str]],
    live_quota: dict[str, Any] | None,
    c: Ansi,
) -> str:
    lines: list[str] = []
    width = 76

    # Boxed header (modeled after screenshot)
    title_text = "◆ ANTIGRAVITY TOKEN ANALYTICS"
    meta_text = f"[{window_label} | {source_label}]"
    pad = max(1, width - 4 - len(title_text) - len(meta_text))
    lines.append(c.cyan("╭" + "─" * (width - 2) + "╮"))
    lines.append(
        c.cyan("│ ")
        + c.bold(title_text)
        + " " * pad
        + c.dim(meta_text)
        + c.cyan(" │")
    )
    lines.append(c.cyan("╰" + "─" * (width - 2) + "╯"))

    # Top-level counts
    lines.append(
        f"  Sessions: {c.bold(f'{len(overall.sessions):,}')}   "
        f"Projects: {c.bold(f'{project_count:,}')}   "
        f"LLM Calls: {c.bold(f'{overall.calls:,}')}   "
        f"Transcripts: {c.bold(f'{transcript_count:,}')}"
    )
    lines.append("")

    if overall.calls == 0:
        lines.append("  No LLM calls found for the selected filters.")
        return "\n".join(lines)

    # Token tree breakdown (explicitly separating cache read vs cache write)
    cw_note = (
        f"Est. API: {fmt_usd(overall.est_cost_cache_write)}"
        if overall.cache_write_tokens > 0
        else c.dim(
            f"not logged sep. (cold fills: {fmt_compact(overall.cold_fill_tokens)} / {overall.cold_calls:,} calls)"
        )
    )
    think_note = (
        c.dim(f"  (think: {fmt_compact(overall.thinking_tokens)})")
        if overall.thinking_tokens > 0
        else ""
    )

    lines.append(
        f"  {c.bold('Total Tokens'.ljust(22))} "
        f"{c.bold_cyan(f'{fmt_compact(overall.total_tokens):>9}')}  "
        f"{c.dim(f'({overall.total_tokens:>13,})')}"
    )
    lines.append(
        f"    ├─ {'Input (new)':<15} "
        f"{fmt_compact(overall.input_tokens):>9}  "
        f"{c.dim(f'({overall.input_tokens:>13,})')}   "
        f"Est. API: {fmt_usd(overall.est_cost_input)}"
    )
    lines.append(
        f"    ├─ {'Cache read':<15} "
        f"{fmt_compact(overall.cache_read_tokens):>9}  "
        f"{c.dim(f'({overall.cache_read_tokens:>13,})')}   "
        f"Est. API: {fmt_usd(overall.est_cost_cache_read)}"
    )
    lines.append(
        f"    ├─ {'Cache write':<15} "
        f"{fmt_compact(overall.cache_write_tokens):>9}  "
        f"{c.dim(f'({overall.cache_write_tokens:>13,})')}   "
        f"{cw_note}"
    )
    lines.append(
        f"    └─ {'Output+think':<15} "
        f"{fmt_compact(overall.output_tokens):>9}  "
        f"{c.dim(f'({overall.output_tokens:>13,})')}   "
        f"Est. API: {fmt_usd(overall.est_cost_output)}{think_note}"
    )
    lines.append("")

    # Cache Hit Rate bar + API Cost Equiv.
    rating, rating_color = hit_rate_rating(overall.cache_hit_rate)
    rate_fn = getattr(c, rating_color)
    bar = render_bar(overall.cache_hit_rate, 22, c)
    lines.append(
        f"  {c.bold('Cache Hit Rate'.ljust(22))} {bar}  "
        f"{rate_fn(f'{overall.cache_hit_rate:5.1f}%')}  ({rate_fn(rating)})"
    )
    lines.append(
        f"  {c.bold('API Cost Equiv.'.ljust(22))} "
        f"{c.bold_green(fmt_usd(overall.est_cost_total))}  "
        f"{c.dim(f'(without cache: {fmt_usd(overall.est_cost_no_cache)} -> saved ')}"
        f"{c.green(fmt_usd(overall.est_cost_saved))}{c.dim(')')}"
    )
    lines.append("")

    # Source breakdown table
    source_names = {"app": "Antigravity App", "agy": "agy CLI"}
    lines.append(c.bold("  BY SOURCE"))
    lines.append(
        c.dim(
            f"  {'Source':<18} {'Sess':>5} {'Calls':>6} {'Input New':>10} "
            f"{'Cache Rd':>10} {'Cold/CW':>10} {'Out+Thk':>9} {'Hit%':>6} {'Est. API':>9}"
        )
    )
    lines.append(c.dim("  " + "─" * 89))
    for skey in ("app", "agy"):
        st = by_source.get(skey)
        if not st or st.calls == 0:
            continue
        cw_val = st.cache_write_tokens if st.cache_write_tokens > 0 else st.cold_fill_tokens
        cw_tag = fmt_compact(cw_val) + ("" if st.cache_write_tokens > 0 else "*")
        _, rc = hit_rate_rating(st.cache_hit_rate)
        hit_str = getattr(c, rc)(f"{st.cache_hit_rate:5.1f}%")
        lines.append(
            f"  {source_names[skey]:<18} {len(st.sessions):>5,} {st.calls:>6,} "
            f"{fmt_compact(st.input_tokens):>10} {fmt_compact(st.cache_read_tokens):>10} "
            f"{cw_tag:>10} {fmt_compact(st.output_tokens):>9} {hit_str} "
            f"{fmt_usd(st.est_cost_total):>9}"
        )
    lines.append("")

    # Model breakdown table
    lines.append(c.bold("  BY MODEL"))
    lines.append(
        c.dim(
            f"  {'Model':<30} {'Calls':>6} {'Input New':>10} {'Cache Rd':>10} "
            f"{'Cold/CW':>10} {'Out+Thk':>9} {'Hit%':>6} {'Est. API':>9}"
        )
    )
    lines.append(c.dim("  " + "─" * 96))
    for model, st in sorted(by_model.items(), key=lambda kv: kv[1].est_cost_total, reverse=True):
        m_disp = model if len(model) <= 30 else model[:27] + "..."
        cw_val = st.cache_write_tokens if st.cache_write_tokens > 0 else st.cold_fill_tokens
        cw_tag = fmt_compact(cw_val) + ("" if st.cache_write_tokens > 0 else "*")
        _, rc = hit_rate_rating(st.cache_hit_rate)
        hit_str = getattr(c, rc)(f"{st.cache_hit_rate:5.1f}%")
        lines.append(
            f"  {m_disp:<30} {st.calls:>6,} {fmt_compact(st.input_tokens):>10} "
            f"{fmt_compact(st.cache_read_tokens):>10} {cw_tag:>10} "
            f"{fmt_compact(st.output_tokens):>9} {hit_str} {fmt_usd(st.est_cost_total):>9}"
        )
    if overall.cache_write_tokens == 0:
        lines.append(
            c.dim("  * Cold/CW shows cold-cache fill tokens (calls with cache_read=0); "
                  "Antigravity does not log cache_write_tokens separately.")
        )
    lines.append("")

    # Cache & Quota Burn Insights
    if insights:
        lines.append(c.bold("  CACHE & QUOTA BURN INSIGHTS"))
        for item in insights:
            sev = item["severity"]
            if sev == "HIGH":
                badge = c.bold_red("[HIGH]")
            elif sev == "WARN":
                badge = c.yellow("[WARN]")
            else:
                badge = c.cyan("[INFO]")
            lines.append(f"  {badge} {item['message']}")
        lines.append("")

    # Optional Live Quota
    if live_quota and live_quota.get("groups"):
        lines.append(c.bold("  LIVE QUOTA (agy usage)"))
        for grp in live_quota["groups"]:
            gname = grp.get("name", "Unknown")
            for b in grp.get("buckets", []):
                rem = float(b.get("remaining_fraction", 0.0)) * 100.0
                bname = b.get("name", b.get("window", ""))
                reset = b.get("reset_time", "")
                reset_str = f"  resets {reset}" if reset else ""
                qbar = render_bar(rem, 16, c)
                lines.append(f"  {gname:<24} {bname:<26} {qbar} {rem:5.1f}%{c.dim(reset_str)}")
        lines.append("")

    return "\n".join(lines).rstrip()


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Analyze local Antigravity App and agy CLI token usage and cache efficiency."
    )
    time_grp = p.add_mutually_exclusive_group()
    time_grp.add_argument(
        "--days",
        type=int,
        default=None,
        help="Include only LLM calls from the last N days (e.g. --days 7).",
    )
    time_grp.add_argument(
        "--since",
        type=str,
        default=None,
        help="Include only LLM calls on or after YYYY-MM-DD (UTC).",
    )
    time_grp.add_argument(
        "--all",
        action="store_true",
        help="Include all available local history (default if neither --days nor --since is set).",
    )
    p.add_argument(
        "--source",
        choices=("all", "agy", "cli", "app"),
        default="all",
        help="Filter by source: 'agy' (or 'cli'), 'app' (Antigravity App), or 'all' (default).",
    )
    p.add_argument(
        "--quota",
        action="store_true",
        help="Also query live account quota via `agy usage --json` (offline by default).",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON instead of the terminal summary.",
    )
    p.add_argument(
        "--data-dir",
        type=pathlib.Path,
        default=pathlib.Path.home() / ".gemini",
        help="Path to the .gemini root directory (default: ~/.gemini).",
    )
    p.add_argument(
        "--no-color",
        action="store_true",
        help="Disable ANSI color output.",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    # Ensure UTF-8 stdout on Windows terminals
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    args = build_parser().parse_args(argv)
    source_norm = "agy" if args.source == "cli" else args.source

    now_utc = dt.datetime.now(dt.timezone.utc)
    since_dt: dt.datetime | None = None
    window_label = "All time"
    if args.days is not None:
        if args.days <= 0:
            print("Error: --days must be a positive integer.", file=sys.stderr)
            return 2
        since_dt = now_utc - dt.timedelta(days=args.days)
        window_label = f"Last {args.days}d"
    elif args.since:
        parsed = parse_timestamp(args.since)
        if parsed is None:
            print(f"Error: invalid --since date '{args.since}' (expected YYYY-MM-DD).", file=sys.stderr)
            return 2
        since_dt = parsed
        window_label = f"Since {args.since}"

    source_labels = {"all": "App + agy", "app": "Antigravity App", "agy": "agy CLI"}
    records, projects, transcript_count = collect_records(args.data_dir, source_norm, since_dt)

    overall = BucketStats()
    by_source: dict[str, BucketStats] = defaultdict(BucketStats)
    by_model: dict[str, BucketStats] = defaultdict(BucketStats)

    for rec in records:
        overall.add(rec)
        by_source[rec.source].add(rec)
        by_model[rec.model].add(rec)

    insights = build_burn_insights(overall, by_model)
    live_quota = fetch_live_quota() if args.quota else None

    if args.json:
        payload: dict[str, Any] = {
            "window": window_label,
            "source_filter": source_norm,
            "data_dir": str(args.data_dir),
            "projects": len(projects),
            "transcripts": transcript_count,
            "cache_write_logged_separately": overall.cache_write_tokens > 0,
            "overall": overall.to_dict(),
            "by_source": {k: v.to_dict() for k, v in sorted(by_source.items())},
            "by_model": {
                k: v.to_dict()
                for k, v in sorted(by_model.items(), key=lambda kv: kv[1].est_cost_total, reverse=True)
            },
            "insights": insights,
        }
        if args.quota:
            payload["live_quota"] = live_quota
        print(json.dumps(payload, indent=2))
        return 0

    use_color = (
        not args.no_color
        and os.environ.get("NO_COLOR") is None
        and sys.stdout.isatty()
    )
    c = Ansi(enabled=use_color)
    print(
        render_report(
            overall=overall,
            by_source=by_source,
            by_model=by_model,
            project_count=len(projects),
            transcript_count=transcript_count,
            window_label=window_label,
            source_label=source_labels[source_norm],
            insights=insights,
            live_quota=live_quota,
            c=c,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
