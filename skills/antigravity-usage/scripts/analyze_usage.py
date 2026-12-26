#!/usr/bin/env python3
"""Analyze local Antigravity App and agy CLI token usage, caching, and quota burn.

Reads local Antigravity data under ~/.gemini/antigravity and ~/.gemini/antigravity-cli
using Python standard library only.

Modes:
  - Non-interactive CLI mode (for scripts, pipes, and skill agents): pass any filter
    or output flag (e.g. --days 7, --all, --period weekly, --json, --no-tui), or run
    when stdin/stdout is not a TTY.
  - Interactive TUI mode (for human exploration): run with no arguments in a terminal,
    or pass --tui / -i.
"""

from __future__ import annotations

import argparse
import ctypes
import dataclasses
import datetime as dt
import json
import os
import pathlib
import re
import shutil
import sqlite3
import subprocess
import sys
import urllib.parse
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

PERIOD_PRESETS: list[tuple[str, str, int | None]] = [
    ("today", "Today (24h)", 1),
    ("weekly", "Weekly (7d)", 7),
    ("monthly", "Monthly (30d)", 30),
    ("yearly", "Yearly (365d)", 365),
    ("all", "All time", None),
]
PERIOD_DAYS_MAP: dict[str, tuple[str, int | None]] = {
    k: (label, days) for k, label, days in PERIOD_PRESETS
}

ANSI_RE = re.compile(r"\033\[[0-9;]*[A-Za-z]")


def strip_ansi(text: str) -> str:
    return ANSI_RE.sub("", text)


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


def normalize_project_name(uris: list[str], project_id: str) -> str:
    """Turn a workspace URI or project_id into a compact, readable project label."""
    if uris:
        raw = urllib.parse.unquote(uris[0]).rstrip("/\\")
        if raw.startswith("file:///"):
            raw = raw[8:]
        elif raw.startswith("file://"):
            raw = raw[7:]
        parts = [p for p in re.split(r"[/\\]+", raw) if p]
        if parts:
            name = parts[-1]
            home_name = pathlib.Path.home().name
            if name.lower() == home_name.lower():
                return f"~ ({name})"
            return name
    if project_id:
        if project_id == "default-cli-project":
            return "(CLI default)"
        return project_id[:16]
    return "(unassigned)"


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
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    if " " in s and "T" not in s:
        s = s.replace(" ", "T", 1)
    dot_idx = s.find(".")
    if dot_idx != -1:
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
    project: str
    session_title: str
    has_transcript: bool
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


@dataclasses.dataclass
class SessionInfo:
    key: str
    session_id: str
    source: str
    project: str
    title: str
    last_ts: dt.datetime | None = None
    stats: BucketStats = dataclasses.field(default_factory=BucketStats)


@dataclasses.dataclass
class AggregatedView:
    overall: BucketStats
    by_source: dict[str, BucketStats]
    by_model: dict[str, BucketStats]
    by_project: dict[str, BucketStats]
    by_day: dict[str, BucketStats]
    by_session: dict[str, SessionInfo]
    project_count: int
    transcript_count: int
    insights: list[dict[str, str]]


# ---------------------------------------------------------------------------
# Log discovery & loading
# ---------------------------------------------------------------------------
def load_summaries(root: pathlib.Path) -> dict[str, dict[str, Any]]:
    """Read conversation_summaries.db for project URIs, titles, and fallback timestamps."""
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
            uris: list[str] = []
            if uris_raw:
                try:
                    parsed = json.loads(uris_raw)
                    if isinstance(parsed, list):
                        uris = [str(u) for u in parsed if u]
                except json.JSONDecodeError:
                    pass
            result[cid] = {
                "last_modified": parse_timestamp(lmt),
                "project": normalize_project_name(uris, str(proj_id or "")),
                "title": (title or "").strip(),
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


def load_all_records(gemini_dir: pathlib.Path) -> list[CallRecord]:
    """Load all local Antigravity App and agy CLI CallRecords into memory once."""
    source_roots = [
        ("app", gemini_dir / "antigravity"),
        ("agy", gemini_dir / "antigravity-cli"),
    ]
    records: list[CallRecord] = []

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
            project = summary.get("project") or "(unassigned)"
            title = summary.get("title") or cid[:12]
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
            has_tp = tp_path is not None

            session_calls: list[CallRecord] = []
            if db_calls:
                for i, dc in enumerate(db_calls):
                    ts = (
                        tp_calls[i]["timestamp"]
                        if i < len(tp_calls) and tp_calls[i]["timestamp"]
                        else fallback_ts
                    )
                    cw = dc["cache_write_tokens"]
                    if cw == 0 and i < len(tp_calls):
                        cw = tp_calls[i]["cache_write_tokens"]
                    session_calls.append(
                        CallRecord(
                            source=source_key,
                            session_id=cid,
                            model=dc["model"],
                            project=project,
                            session_title=title,
                            has_transcript=has_tp,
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
                            project=project,
                            session_title=title,
                            has_transcript=has_tp,
                            timestamp=tc["timestamp"] or fallback_ts,
                            input_tokens=tc["input_tokens"],
                            cache_read_tokens=tc["cache_read_tokens"],
                            cache_write_tokens=tc["cache_write_tokens"],
                            output_tokens=tc["output_tokens"],
                            thinking_tokens=tc["thinking_tokens"],
                        )
                    )

            # Classify cold calls & mid-session cache resets within the full session
            for idx, rec in enumerate(session_calls):
                if rec.cache_read_tokens == 0 and rec.input_tokens > 0:
                    rec.is_cold_call = True
                    if idx > 0:
                        rec.is_mid_session_reset = True

            records.extend(session_calls)

    return records


def aggregate_records(
    all_records: list[CallRecord],
    source_filter: str = "all",
    since_dt: dt.datetime | None = None,
    model_filter: str | None = None,
    project_filter: str | None = None,
) -> AggregatedView:
    """Filter records in memory and compute all grouped breakdowns."""
    overall = BucketStats()
    by_source: dict[str, BucketStats] = defaultdict(BucketStats)
    by_model: dict[str, BucketStats] = defaultdict(BucketStats)
    by_project: dict[str, BucketStats] = defaultdict(BucketStats)
    by_day: dict[str, BucketStats] = defaultdict(BucketStats)
    by_session: dict[str, SessionInfo] = {}
    transcripts_used: set[str] = set()

    model_q = model_filter.lower() if model_filter else None
    project_q = project_filter.lower() if project_filter else None

    for rec in all_records:
        if source_filter != "all" and rec.source != source_filter:
            continue
        if since_dt is not None:
            if rec.timestamp is None or rec.timestamp < since_dt:
                continue
        if model_q and model_q not in rec.model.lower():
            continue
        if project_q and project_q not in rec.project.lower():
            continue

        overall.add(rec)
        by_source[rec.source].add(rec)
        by_model[rec.model].add(rec)
        by_project[rec.project].add(rec)

        day_key = (
            rec.timestamp.astimezone().strftime("%Y-%m-%d")
            if rec.timestamp is not None
            else "unknown"
        )
        by_day[day_key].add(rec)

        skey = f"{rec.source}:{rec.session_id}"
        if skey not in by_session:
            by_session[skey] = SessionInfo(
                key=skey,
                session_id=rec.session_id,
                source=rec.source,
                project=rec.project,
                title=rec.session_title,
                last_ts=rec.timestamp,
            )
        sinfo = by_session[skey]
        sinfo.stats.add(rec)
        if rec.timestamp is not None and (sinfo.last_ts is None or rec.timestamp > sinfo.last_ts):
            sinfo.last_ts = rec.timestamp

        if rec.has_transcript:
            transcripts_used.add(skey)

    real_projects = {p for p in by_project.keys() if p != "(unassigned)"}
    project_count = len(real_projects) if real_projects else len(by_project)
    insights = build_burn_insights(overall, by_model)

    return AggregatedView(
        overall=overall,
        by_source=by_source,
        by_model=by_model,
        by_project=by_project,
        by_day=by_day,
        by_session=by_session,
        project_count=project_count,
        transcript_count=len(transcripts_used),
        insights=insights,
    )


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
# Formatting & insights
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

    def reverse(self, s: str) -> str:
        return self._w("7", s)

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

    def bg_cyan(self, s: str) -> str:
        return self._w("1;30;46", s)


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


def render_volume_bar(val: float, max_val: float, width: int, c: Ansi) -> str:
    if max_val <= 0 or val <= 0:
        return c.dim("░" * width)
    filled = max(1, int(round(min(1.0, val / max_val) * width)))
    return c.cyan("█" * filled) + c.dim("░" * (width - filled))


def build_burn_insights(
    overall: BucketStats,
    by_model: dict[str, BucketStats],
) -> list[dict[str, str]]:
    """Identify where cache-write volume, cold resets, or low hit rates drive quota burn."""
    insights: list[dict[str, str]] = []

    # 1. Models with low cache hit rate (< 70%) and meaningful volume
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

    # 2. Top 3 models with high mid-session cache reset volume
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

    # 3. Explicit cache-write overhead if logged, or Claude cold-write note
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

    # 4. Top cost driver summary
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


# ---------------------------------------------------------------------------
# Non-interactive CLI report renderer (preserved for skill agents & scripts)
# ---------------------------------------------------------------------------
def render_token_summary_block(
    view: AggregatedView,
    c: Ansi,
) -> list[str]:
    overall = view.overall
    lines: list[str] = []
    lines.append(
        f"  Sessions: {c.bold(f'{len(overall.sessions):,}')}   "
        f"Projects: {c.bold(f'{view.project_count:,}')}   "
        f"LLM Calls: {c.bold(f'{overall.calls:,}')}   "
        f"Transcripts: {c.bold(f'{view.transcript_count:,}')}"
    )
    lines.append("")

    if overall.calls == 0:
        lines.append("  No LLM calls found for the selected filters.")
        return lines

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
    return lines


def render_report(
    view: AggregatedView,
    window_label: str,
    source_label: str,
    model_filter: str | None,
    project_filter: str | None,
    live_quota: dict[str, Any] | None,
    c: Ansi,
) -> str:
    lines: list[str] = []
    width = 76

    meta_parts = [window_label, source_label]
    if model_filter:
        meta_parts.append(f"model:{model_filter}")
    if project_filter:
        meta_parts.append(f"proj:{project_filter}")
    title_text = "◆ ANTIGRAVITY TOKEN ANALYTICS"
    meta_text = f"[{' | '.join(meta_parts)}]"
    box_w = max(width, len(title_text) + len(meta_text) + 6)
    pad = max(1, box_w - 4 - len(title_text) - len(meta_text))
    lines.append(c.cyan("╭" + "─" * (box_w - 2) + "╮"))
    lines.append(
        c.cyan("│ ") + c.bold(title_text) + " " * pad + c.dim(meta_text) + c.cyan(" │")
    )
    lines.append(c.cyan("╰" + "─" * (box_w - 2) + "╯"))

    lines.extend(render_token_summary_block(view, c))
    if view.overall.calls == 0:
        return "\n".join(lines)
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
        st = view.by_source.get(skey)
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
    for model, st in sorted(
        view.by_model.items(), key=lambda kv: kv[1].est_cost_total, reverse=True
    ):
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
    if view.overall.cache_write_tokens == 0:
        lines.append(
            c.dim(
                "  * Cold/CW shows cold-cache fill tokens (calls with cache_read=0); "
                "Antigravity does not log cache_write_tokens separately."
            )
        )
    lines.append("")

    # Cache & Quota Burn Insights
    if view.insights:
        lines.append(c.bold("  CACHE & QUOTA BURN INSIGHTS"))
        for item in view.insights:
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
# Interactive TUI (pure stdlib: Windows msvcrt + VT mode, POSIX termios/tty)
# ---------------------------------------------------------------------------
TUI_TABS = ["Overview", "Models", "Projects", "Daily Trend", "Sessions"]
SORT_MODES = [
    ("cost", "Est. API"),
    ("tokens", "Total Tokens"),
    ("hit_asc", "Lowest Hit%"),
    ("resets", "Cold Resets"),
    ("calls", "Calls"),
]
SOURCE_CYCLE = [("all", "App + agy"), ("app", "Antigravity App"), ("agy", "agy CLI")]


def _enable_windows_vt() -> None:
    if os.name != "nt":
        return
    try:
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
        mode = ctypes.c_ulong()
        if kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            kernel32.SetConsoleMode(handle, mode.value | 0x0004)  # ENABLE_VIRTUAL_TERMINAL_PROCESSING
    except Exception:
        pass


def _read_key() -> str:
    """Read a single keypress cross-platform, returning normalized key names."""
    if os.name == "nt":
        import msvcrt

        ch = msvcrt.getwch()
        if ch in ("\x00", "\xe0"):
            ext = msvcrt.getwch()
            return {"H": "UP", "P": "DOWN", "K": "LEFT", "M": "RIGHT"}.get(ext, "")
        if ch == "\r":
            return "ENTER"
        if ch == "\t":
            return "TAB"
        if ch == "\x1b":
            return "ESC"
        if ch == "\x03":
            return "CTRL_C"
        return ch.lower()

    import termios
    import tty

    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        ch = sys.stdin.read(1)
        if ch == "\x1b":
            # Check for escape sequence (arrow keys / shift-tab)
            import select

            if select.select([sys.stdin], [], [], 0.03)[0]:
                seq = sys.stdin.read(1)
                if seq == "[" and select.select([sys.stdin], [], [], 0.03)[0]:
                    code = sys.stdin.read(1)
                    return {
                        "A": "UP",
                        "B": "DOWN",
                        "C": "RIGHT",
                        "D": "LEFT",
                        "Z": "SHIFT_TAB",
                    }.get(code, "ESC")
            return "ESC"
        if ch in ("\r", "\n"):
            return "ENTER"
        if ch == "\t":
            return "TAB"
        if ch == "\x03":
            return "CTRL_C"
        return ch.lower()
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)


def _sort_bucket_items(
    items: list[tuple[str, BucketStats]], sort_key: str
) -> list[tuple[str, BucketStats]]:
    if sort_key == "tokens":
        return sorted(items, key=lambda kv: kv[1].total_tokens, reverse=True)
    if sort_key == "hit_asc":
        return sorted(items, key=lambda kv: (kv[1].cache_hit_rate, -kv[1].calls))
    if sort_key == "resets":
        return sorted(items, key=lambda kv: kv[1].mid_session_reset_tokens, reverse=True)
    if sort_key == "calls":
        return sorted(items, key=lambda kv: kv[1].calls, reverse=True)
    return sorted(items, key=lambda kv: kv[1].est_cost_total, reverse=True)


def _sort_sessions(items: list[SessionInfo], sort_key: str) -> list[SessionInfo]:
    if sort_key == "tokens":
        return sorted(items, key=lambda s: s.stats.total_tokens, reverse=True)
    if sort_key == "hit_asc":
        return sorted(items, key=lambda s: (s.stats.cache_hit_rate, -s.stats.calls))
    if sort_key == "resets":
        return sorted(items, key=lambda s: s.stats.mid_session_reset_tokens, reverse=True)
    if sort_key == "calls":
        return sorted(items, key=lambda s: s.stats.calls, reverse=True)
    return sorted(items, key=lambda s: s.stats.est_cost_total, reverse=True)


def _clip_line(line: str, max_w: int) -> str:
    """Clip a line (preserving ANSI) if its visible width exceeds max_w."""
    if max_w <= 4 or len(strip_ansi(line)) <= max_w:
        return line
    out: list[str] = []
    vis = 0
    i = 0
    n = len(line)
    while i < n and vis < max_w - 1:
        if line[i] == "\033":
            m = ANSI_RE.match(line, i)
            if m:
                out.append(m.group(0))
                i = m.end()
                continue
        out.append(line[i])
        vis += 1
        i += 1
    out.append("…\033[0m")
    return "".join(out)


@dataclasses.dataclass
class TuiState:
    period_idx: int = 4  # Default: All time (index 4 in PERIOD_PRESETS)
    source_idx: int = 0  # Default: All
    tab_idx: int = 0  # 0=Overview, 1=Models, 2=Projects, 3=Daily, 4=Sessions
    sort_idx: int = 0  # 0=Est. API
    model_filter: str | None = None
    project_filter: str | None = None
    cursor: int = 0
    show_quota: bool = False
    live_quota: dict[str, Any] | None = None
    status_msg: str = ""


def render_tui_frame(
    all_records: list[CallRecord],
    state: TuiState,
    term_w: int,
    term_h: int,
    c: Ansi,
) -> tuple[str, list[str]]:
    """Render one full TUI frame and return (frame_text, selectable_row_keys)."""
    period_key, period_label, period_days = PERIOD_PRESETS[state.period_idx]
    source_key, source_label = SOURCE_CYCLE[state.source_idx]
    sort_key, sort_label = SORT_MODES[state.sort_idx]

    since_dt = (
        dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=period_days)
        if period_days is not None
        else None
    )
    view = aggregate_records(
        all_records=all_records,
        source_filter=source_key,
        since_dt=since_dt,
        model_filter=state.model_filter,
        project_filter=state.project_filter,
    )

    lines: list[str] = []
    box_w = min(max(76, term_w - 2), 112)

    # 1. Header box
    title = "◆ ANTIGRAVITY TOKEN ANALYTICS  (Interactive TUI)"
    badge = f"[{period_label} | {source_label}]"
    pad = max(1, box_w - 4 - len(title) - len(badge))
    lines.append(c.cyan("╭" + "─" * (box_w - 2) + "╮"))
    lines.append(c.cyan("│ ") + c.bold(title) + " " * pad + c.dim(badge) + c.cyan(" │"))
    lines.append(c.cyan("╰" + "─" * (box_w - 2) + "╯"))

    # 2. Period pills + active filters
    pills: list[str] = []
    for idx, (_, plabel, _) in enumerate(PERIOD_PRESETS):
        short = plabel.split(" ")[0]
        tag = f"[{idx + 1}] {short}"
        pills.append(c.bg_cyan(f" {tag} ") if idx == state.period_idx else c.dim(tag))
    filter_bits = [f"Source: {c.bold(source_label)}"]
    if state.model_filter:
        filter_bits.append(f"Model: {c.bold_cyan(state.model_filter)}")
    if state.project_filter:
        filter_bits.append(f"Project: {c.bold_cyan(state.project_filter)}")
    lines.append("  " + "  ".join(pills) + "   " + c.dim("│") + "   " + "  ".join(filter_bits))

    # 3. Tab bar
    tabs: list[str] = []
    for idx, tname in enumerate(TUI_TABS):
        if idx == state.tab_idx:
            tabs.append(c.bg_cyan(f" {tname} "))
        else:
            tabs.append(c.dim(f" {tname} "))
    lines.append("  " + " ".join(tabs) + "   " + c.dim(f"(Sort: {sort_label})"))
    lines.append(c.dim("  " + "─" * (box_w - 4)))

    # 4. Tab body
    selectable_keys: list[str] = []
    body_budget = max(8, term_h - len(lines) - 4)

    if state.tab_idx == 0:
        # OVERVIEW TAB
        lines.extend(render_token_summary_block(view, c))
        if view.overall.calls > 0:
            lines.append("")
            # Compact source breakdown
            source_names = {"app": "Antigravity App", "agy": "agy CLI"}
            lines.append(c.bold("  BY SOURCE"))
            lines.append(
                c.dim(
                    f"  {'Source':<18} {'Sess':>5} {'Calls':>6} {'Input New':>10} "
                    f"{'Cache Rd':>10} {'Cold/CW':>10} {'Out+Thk':>9} {'Hit%':>6} {'Est. API':>9}"
                )
            )
            for skey in ("app", "agy"):
                st = view.by_source.get(skey)
                if not st or st.calls == 0:
                    continue
                cw_val = st.cache_write_tokens if st.cache_write_tokens > 0 else st.cold_fill_tokens
                cw_tag = fmt_compact(cw_val) + ("" if st.cache_write_tokens > 0 else "*")
                _, rc = hit_rate_rating(st.cache_hit_rate)
                lines.append(
                    f"  {source_names[skey]:<18} {len(st.sessions):>5,} {st.calls:>6,} "
                    f"{fmt_compact(st.input_tokens):>10} {fmt_compact(st.cache_read_tokens):>10} "
                    f"{cw_tag:>10} {fmt_compact(st.output_tokens):>9} "
                    f"{getattr(c, rc)(f'{st.cache_hit_rate:5.1f}%')} {fmt_usd(st.est_cost_total):>9}"
                )
            lines.append("")
            if view.insights:
                lines.append(c.bold("  CACHE & QUOTA BURN INSIGHTS"))
                for item in view.insights[:5]:
                    sev = item["severity"]
                    badge_s = (
                        c.bold_red("[HIGH]")
                        if sev == "HIGH"
                        else c.yellow("[WARN]")
                        if sev == "WARN"
                        else c.cyan("[INFO]")
                    )
                    lines.append(f"  {badge_s} {item['message']}")
        if state.show_quota and state.live_quota and state.live_quota.get("groups"):
            lines.append("")
            lines.append(c.bold("  LIVE QUOTA (agy usage)"))
            for grp in state.live_quota["groups"]:
                gname = grp.get("name", "Unknown")
                for b in grp.get("buckets", []):
                    rem = float(b.get("remaining_fraction", 0.0)) * 100.0
                    bname = b.get("name", b.get("window", ""))
                    reset = b.get("reset_time", "")
                    reset_str = f"  resets {reset}" if reset else ""
                    lines.append(
                        f"  {gname:<24} {bname:<26} {render_bar(rem, 16, c)} {rem:5.1f}%{c.dim(reset_str)}"
                    )

    elif state.tab_idx == 1:
        # MODELS TAB (interactive selection -> Enter filters to model)
        sorted_models = _sort_bucket_items(list(view.by_model.items()), sort_key)
        selectable_keys = [m for m, _ in sorted_models]
        if selectable_keys:
            state.cursor = max(0, min(state.cursor, len(selectable_keys) - 1))
        else:
            state.cursor = 0
        lines.append(
            c.bold("  MODELS ")
            + c.dim("(↑/↓ select, Enter filter to model, o sort, c clear filter)")
        )
        lines.append(
            c.dim(
                f"    {'Model':<30} {'Calls':>6} {'Input New':>10} {'Cache Rd':>10} "
                f"{'Cold/CW':>10} {'Out+Thk':>9} {'Hit%':>6} {'Est. API':>9}"
            )
        )
        lines.append(c.dim("  " + "─" * 98))
        max_rows = max(4, body_budget - 4)
        start = max(0, state.cursor - max_rows + 1)
        for idx in range(start, min(len(sorted_models), start + max_rows)):
            model, st = sorted_models[idx]
            m_disp = model if len(model) <= 30 else model[:27] + "..."
            cw_val = st.cache_write_tokens if st.cache_write_tokens > 0 else st.cold_fill_tokens
            cw_tag = fmt_compact(cw_val) + ("" if st.cache_write_tokens > 0 else "*")
            _, rc = hit_rate_rating(st.cache_hit_rate)
            hit_s = getattr(c, rc)(f"{st.cache_hit_rate:5.1f}%")
            prefix = c.bold_cyan("▸ ") if idx == state.cursor else "  "
            row = (
                f"  {prefix}{m_disp:<30} {st.calls:>6,} {fmt_compact(st.input_tokens):>10} "
                f"{fmt_compact(st.cache_read_tokens):>10} {cw_tag:>10} "
                f"{fmt_compact(st.output_tokens):>9} {hit_s} {fmt_usd(st.est_cost_total):>9}"
            )
            lines.append(c.reverse(strip_ansi(row)) if idx == state.cursor else row)
        if not sorted_models:
            lines.append("  No models matched the current filters.")

    elif state.tab_idx == 2:
        # PROJECTS TAB (interactive selection -> Enter filters to project)
        sorted_projs = _sort_bucket_items(list(view.by_project.items()), sort_key)
        selectable_keys = [p for p, _ in sorted_projs]
        if selectable_keys:
            state.cursor = max(0, min(state.cursor, len(selectable_keys) - 1))
        else:
            state.cursor = 0
        lines.append(
            c.bold("  PROJECTS ")
            + c.dim("(↑/↓ select, Enter filter to project, o sort, c clear filter)")
        )
        lines.append(
            c.dim(
                f"    {'Project':<26} {'Sess':>5} {'Calls':>6} {'Input New':>10} "
                f"{'Cache Rd':>10} {'Cold/CW':>10} {'Out+Thk':>9} {'Hit%':>6} {'Est. API':>9}"
            )
        )
        lines.append(c.dim("  " + "─" * 100))
        max_rows = max(4, body_budget - 4)
        start = max(0, state.cursor - max_rows + 1)
        for idx in range(start, min(len(sorted_projs), start + max_rows)):
            proj, st = sorted_projs[idx]
            p_disp = proj if len(proj) <= 26 else proj[:23] + "..."
            cw_val = st.cache_write_tokens if st.cache_write_tokens > 0 else st.cold_fill_tokens
            cw_tag = fmt_compact(cw_val) + ("" if st.cache_write_tokens > 0 else "*")
            _, rc = hit_rate_rating(st.cache_hit_rate)
            hit_s = getattr(c, rc)(f"{st.cache_hit_rate:5.1f}%")
            prefix = c.bold_cyan("▸ ") if idx == state.cursor else "  "
            row = (
                f"  {prefix}{p_disp:<26} {len(st.sessions):>5,} {st.calls:>6,} "
                f"{fmt_compact(st.input_tokens):>10} {fmt_compact(st.cache_read_tokens):>10} "
                f"{cw_tag:>10} {fmt_compact(st.output_tokens):>9} {hit_s} {fmt_usd(st.est_cost_total):>9}"
            )
            lines.append(c.reverse(strip_ansi(row)) if idx == state.cursor else row)
        if not sorted_projs:
            lines.append("  No projects matched the current filters.")

    elif state.tab_idx == 3:
        # DAILY TREND TAB
        day_items = sorted(
            [(d, st) for d, st in view.by_day.items() if d != "unknown"],
            key=lambda kv: kv[0],
            reverse=True,
        )
        max_rows = max(4, body_budget - 4)
        shown = day_items[:max_rows]
        max_tok = max((st.total_tokens for _, st in shown), default=1)
        lines.append(c.bold("  DAILY TREND ") + c.dim("(most recent days first)"))
        lines.append(
            c.dim(
                f"  {'Date':<12} {'Tokens':>9}  {'Volume':<22} {'Calls':>6} "
                f"{'Cold/CW':>9} {'Hit%':>6} {'Est. API':>9}"
            )
        )
        lines.append(c.dim("  " + "─" * 82))
        for day_str, st in shown:
            bar = render_volume_bar(st.total_tokens, max_tok, 22, c)
            cw_val = st.cache_write_tokens if st.cache_write_tokens > 0 else st.cold_fill_tokens
            _, rc = hit_rate_rating(st.cache_hit_rate)
            lines.append(
                f"  {day_str:<12} {fmt_compact(st.total_tokens):>9}  {bar} "
                f"{st.calls:>6,} {fmt_compact(cw_val):>9} "
                f"{getattr(c, rc)(f'{st.cache_hit_rate:5.1f}%')} {fmt_usd(st.est_cost_total):>9}"
            )
        if not shown:
            lines.append("  No daily data for the selected filters.")

    elif state.tab_idx == 4:
        # SESSIONS TAB
        sorted_sess = _sort_sessions(list(view.by_session.values()), sort_key)
        max_rows = max(4, body_budget - 4)
        lines.append(
            c.bold("  TOP SESSIONS ") + c.dim(f"(sorted by {sort_label}; press o to change sort)")
        )
        lines.append(
            c.dim(
                f"  {'Date':<10} {'Src':<4} {'Project':<16} {'Title':<24} "
                f"{'Calls':>5} {'Tokens':>8} {'Hit%':>6} {'Est. API':>9}"
            )
        )
        lines.append(c.dim("  " + "─" * 90))
        for sinfo in sorted_sess[:max_rows]:
            dstr = sinfo.last_ts.astimezone().strftime("%Y-%m-%d") if sinfo.last_ts else "unknown"
            pdisp = sinfo.project if len(sinfo.project) <= 16 else sinfo.project[:13] + "..."
            tdisp = sinfo.title if len(sinfo.title) <= 24 else sinfo.title[:21] + "..."
            _, rc = hit_rate_rating(sinfo.stats.cache_hit_rate)
            lines.append(
                f"  {dstr:<10} {sinfo.source:<4} {pdisp:<16} {tdisp:<24} "
                f"{sinfo.stats.calls:>5,} {fmt_compact(sinfo.stats.total_tokens):>8} "
                f"{getattr(c, rc)(f'{sinfo.stats.cache_hit_rate:5.1f}%')} "
                f"{fmt_usd(sinfo.stats.est_cost_total):>9}"
            )
        if not sorted_sess:
            lines.append("  No sessions matched the current filters.")

    # Trim body to terminal height leaving room for footer
    max_body_lines = max(6, term_h - 3)
    if len(lines) > max_body_lines:
        lines = lines[:max_body_lines]

    # 5. Footer hotkey bar
    lines.append("")
    if state.status_msg:
        lines.append("  " + c.yellow(state.status_msg))
    footer = (
        "  [1-5]Period [Tab/←→]View [s]Src [m]Model [p]Proj [o]Sort [u]Quota [c]Clear [r]Reload [q]Quit"
    )
    lines.append(c.dim(footer))

    clipped = [_clip_line(line, term_w) for line in lines]
    return "\n".join(clipped), selectable_keys


def run_tui(
    gemini_dir: pathlib.Path,
    initial_period_idx: int = 4,
    initial_source_idx: int = 0,
    initial_model: str | None = None,
    initial_project: str | None = None,
    initial_quota: bool = False,
) -> int:
    _enable_windows_vt()
    c = Ansi(enabled=os.environ.get("NO_COLOR") is None)
    all_records = load_all_records(gemini_dir)

    state = TuiState(
        period_idx=initial_period_idx,
        source_idx=initial_source_idx,
        model_filter=initial_model,
        project_filter=initial_project,
        show_quota=initial_quota,
        live_quota=fetch_live_quota() if initial_quota else None,
    )

    all_models_sorted = sorted({r.model for r in all_records})
    all_projects_sorted = sorted({r.project for r in all_records})

    # Enter alternate screen & hide cursor
    sys.stdout.write("\033[?1049h\033[?25l")
    sys.stdout.flush()
    try:
        while True:
            tsize = shutil.get_terminal_size((100, 32))
            frame, selectable = render_tui_frame(all_records, state, tsize.columns, tsize.lines, c)
            sys.stdout.write("\033[H" + frame + "\033[J")
            sys.stdout.flush()
            state.status_msg = ""

            key = _read_key()
            if key in ("q", "ESC", "CTRL_C"):
                break
            elif key in ("1", "2", "3", "4", "5"):
                state.period_idx = int(key) - 1
                state.cursor = 0
            elif key in ("TAB", "RIGHT"):
                state.tab_idx = (state.tab_idx + 1) % len(TUI_TABS)
                state.cursor = 0
            elif key in ("SHIFT_TAB", "LEFT"):
                state.tab_idx = (state.tab_idx - 1) % len(TUI_TABS)
                state.cursor = 0
            elif key == "UP":
                if selectable:
                    state.cursor = (state.cursor - 1) % len(selectable)
            elif key == "DOWN":
                if selectable:
                    state.cursor = (state.cursor + 1) % len(selectable)
            elif key == "ENTER":
                if state.tab_idx == 1 and selectable:
                    chosen = selectable[state.cursor]
                    state.model_filter = None if state.model_filter == chosen else chosen
                    state.tab_idx = 0
                elif state.tab_idx == 2 and selectable:
                    chosen = selectable[state.cursor]
                    state.project_filter = None if state.project_filter == chosen else chosen
                    state.tab_idx = 0
            elif key == "s":
                state.source_idx = (state.source_idx + 1) % len(SOURCE_CYCLE)
                state.cursor = 0
            elif key == "o":
                state.sort_idx = (state.sort_idx + 1) % len(SORT_MODES)
                state.cursor = 0
            elif key == "m":
                if not all_models_sorted:
                    continue
                if state.model_filter is None:
                    state.model_filter = all_models_sorted[0]
                else:
                    try:
                        idx = all_models_sorted.index(state.model_filter)
                        state.model_filter = (
                            all_models_sorted[idx + 1] if idx + 1 < len(all_models_sorted) else None
                        )
                    except ValueError:
                        state.model_filter = None
                state.cursor = 0
            elif key == "p":
                if not all_projects_sorted:
                    continue
                if state.project_filter is None:
                    state.project_filter = all_projects_sorted[0]
                else:
                    try:
                        idx = all_projects_sorted.index(state.project_filter)
                        state.project_filter = (
                            all_projects_sorted[idx + 1]
                            if idx + 1 < len(all_projects_sorted)
                            else None
                        )
                    except ValueError:
                        state.project_filter = None
                state.cursor = 0
            elif key == "c":
                state.model_filter = None
                state.project_filter = None
                state.source_idx = 0
                state.cursor = 0
                state.status_msg = "Cleared model, project, and source filters."
            elif key == "u":
                if not state.show_quota or state.live_quota is None:
                    state.status_msg = "Fetching live quota from agy usage..."
                    sys.stdout.write("\033[H" + frame + "\033[J")
                    sys.stdout.flush()
                    state.live_quota = fetch_live_quota()
                    state.show_quota = state.live_quota is not None
                    if not state.show_quota:
                        state.status_msg = "Live quota unavailable (`agy usage --json` failed)."
                    else:
                        state.tab_idx = 0
                else:
                    state.show_quota = False
            elif key == "r":
                all_records = load_all_records(gemini_dir)
                all_models_sorted = sorted({r.model for r in all_records})
                all_projects_sorted = sorted({r.project for r in all_records})
                state.status_msg = f"Reloaded {len(all_records):,} LLM calls from disk."
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write("\033[?25h\033[?1049l")
        sys.stdout.flush()
    return 0


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Analyze local Antigravity App and agy CLI token usage and cache efficiency. "
            "Run with no arguments in a terminal for the interactive TUI, or pass flags "
            "for non-interactive CLI/agent output."
        )
    )
    time_grp = p.add_mutually_exclusive_group()
    time_grp.add_argument(
        "--period",
        choices=("today", "weekly", "monthly", "yearly", "all"),
        default=None,
        help="Preset time window: today (24h), weekly (7d), monthly (30d), yearly (365d), or all.",
    )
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
        help="Include all available local history (non-interactive summary).",
    )
    p.add_argument(
        "--source",
        choices=("all", "agy", "cli", "app"),
        default=None,
        help="Filter by source: 'agy' (or 'cli'), 'app' (Antigravity App), or 'all'.",
    )
    p.add_argument(
        "--model",
        type=str,
        default=None,
        help="Filter to models matching this substring (case-insensitive, e.g. 'neon').",
    )
    p.add_argument(
        "--project",
        type=str,
        default=None,
        help="Filter to projects matching this substring (case-insensitive).",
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
    mode_grp = p.add_mutually_exclusive_group()
    mode_grp.add_argument(
        "--tui",
        "-i",
        "--interactive",
        dest="tui",
        action="store_true",
        help="Launch the interactive terminal UI (default when run with no flags in a TTY).",
    )
    mode_grp.add_argument(
        "--no-tui",
        action="store_true",
        help="Force non-interactive stdout report even when run in a TTY with no flags.",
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
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    raw_argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(raw_argv)

    source_norm = "all" if args.source is None else ("agy" if args.source == "cli" else args.source)
    is_tty = sys.stdin.isatty() and sys.stdout.isatty()

    # Launch interactive TUI when explicitly requested (--tui/-i), OR when a human
    # invokes the script in an interactive TTY with no arguments at all.
    wants_tui = args.tui or (len(raw_argv) == 0 and is_tty and not args.no_tui)
    if wants_tui and not args.json and is_tty:
        period_idx = 4
        if args.period is not None:
            period_idx = [k for k, _, _ in PERIOD_PRESETS].index(args.period)
        source_idx = [k for k, _ in SOURCE_CYCLE].index(source_norm)
        return run_tui(
            gemini_dir=args.data_dir,
            initial_period_idx=period_idx,
            initial_source_idx=source_idx,
            initial_model=args.model,
            initial_project=args.project,
            initial_quota=args.quota,
        )

    now_utc = dt.datetime.now(dt.timezone.utc)
    since_dt: dt.datetime | None = None
    window_label = "All time"
    if args.period is not None:
        plabel, pdays = PERIOD_DAYS_MAP[args.period]
        window_label = plabel
        if pdays is not None:
            since_dt = now_utc - dt.timedelta(days=pdays)
    elif args.days is not None:
        if args.days <= 0:
            print("Error: --days must be a positive integer.", file=sys.stderr)
            return 2
        since_dt = now_utc - dt.timedelta(days=args.days)
        window_label = f"Last {args.days}d"
    elif args.since:
        parsed = parse_timestamp(args.since)
        if parsed is None:
            print(
                f"Error: invalid --since date '{args.since}' (expected YYYY-MM-DD).",
                file=sys.stderr,
            )
            return 2
        since_dt = parsed
        window_label = f"Since {args.since}"

    source_labels = {"all": "App + agy", "app": "Antigravity App", "agy": "agy CLI"}
    all_records = load_all_records(args.data_dir)
    view = aggregate_records(
        all_records=all_records,
        source_filter=source_norm,
        since_dt=since_dt,
        model_filter=args.model,
        project_filter=args.project,
    )
    live_quota = fetch_live_quota() if args.quota else None

    if args.json:
        payload: dict[str, Any] = {
            "window": window_label,
            "source_filter": source_norm,
            "model_filter": args.model,
            "project_filter": args.project,
            "data_dir": str(args.data_dir),
            "projects": view.project_count,
            "transcripts": view.transcript_count,
            "cache_write_logged_separately": view.overall.cache_write_tokens > 0,
            "overall": view.overall.to_dict(),
            "by_source": {k: v.to_dict() for k, v in sorted(view.by_source.items())},
            "by_model": {
                k: v.to_dict()
                for k, v in sorted(
                    view.by_model.items(), key=lambda kv: kv[1].est_cost_total, reverse=True
                )
            },
            "by_project": {
                k: v.to_dict()
                for k, v in sorted(
                    view.by_project.items(), key=lambda kv: kv[1].est_cost_total, reverse=True
                )
            },
            "insights": view.insights,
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
    if use_color:
        _enable_windows_vt()
    c = Ansi(enabled=use_color)
    print(
        render_report(
            view=view,
            window_label=window_label,
            source_label=source_labels[source_norm],
            model_filter=args.model,
            project_filter=args.project,
            live_quota=live_quota,
            c=c,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
