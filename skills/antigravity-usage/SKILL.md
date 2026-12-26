---
name: antigravity-usage
description: >-
  Analyze local Antigravity App and agy (Antigravity CLI) token usage, cache
  efficiency (cache reads vs. cache writes/cold fills), per-model, per-project,
  and per-source breakdowns, estimated API cost equivalents, and optional live
  quota status. Activate when the user asks about their local Antigravity or
  agy token usage, cache hit rate, quota burn, model/project usage breakdown,
  or session analytics. Do not activate for general Antigravity
  pricing/plan/billing documentation questions or for third-party tools (e.g.,
  Claude Code, Codex, or direct API billing dashboards).
---

# Antigravity Usage Analytics

Analyze local Antigravity App (`~/.gemini/antigravity`) and `agy` CLI
(`~/.gemini/antigravity-cli`) token consumption, prompt cache efficiency, and
quota burn using the bundled standard-library script
[scripts/analyze_usage.py](./scripts/analyze_usage.py).

## Strict Operating Constraint

> **Black-Box Rule (Mandatory):** Treat `scripts/analyze_usage.py` as a black
> box. **NEVER** read, open, inspect, query, or search raw session log files
> directly (including `transcript.jsonl`, `transcript_full.jsonl`,
> `conversations/*.db`, `conversation_summaries.db`, `history.jsonl`, or any
> other files under `~/.gemini/antigravity/` or `~/.gemini/antigravity-cli/`).
> Always run `scripts/analyze_usage.py` with the appropriate CLI flags and
> summarize its output.

> **Non-Interactive Rule for Agents:** When invoked by a human in a terminal
> with no arguments (or `--tui`), the script launches an interactive TUI. As an
> agent, **never** pass `--tui` / `-i`; always pass explicit CLI flags (e.g.,
> `--all`, `--period weekly`, `--days 7`, or `--no-tui`) so it prints the
> compact stdout report and exits immediately.

## Workflow

1. Choose the CLI flags that match the user's request:
   - **Time window**: `--period {today,weekly,monthly,yearly,all}`, `--days N` (e.g., `--days 7`), `--since YYYY-MM-DD`, or `--all`.
   - **Source filter**: `--source all` (default), `--source agy` (CLI only), or `--source app` (Antigravity App only).
   - **Model / Project filters**: `--model <substring>` (e.g., `--model neon`) and `--project <substring>`.
   - **Live quota**: add `--quota` only when the user also asks for current remaining quota / reset times (queries `agy usage --json`; omit `--quota` for purely offline log analysis).
   - **Structured output**: add `--json` if you need machine-readable fields for follow-up calculations.
2. Execute the script (relative to this skill directory):

```bash
python3 scripts/analyze_usage.py --period weekly
```

Common variations:

```bash
# All-time combined breakdown (App + agy CLI)
python3 scripts/analyze_usage.py --all

# Last 30 days for a specific model family, with live quota status
python3 scripts/analyze_usage.py --period monthly --model neon --quota

# Antigravity App only, filtered to a project, JSON output
python3 scripts/analyze_usage.py --days 30 --source app --project loltrivia --json
```

*(On Windows, if `python3` is unavailable or points to the Microsoft Store stub, run with `python` or an installed Python runtime such as `uv run python`.)*

3. Present a concise summary of the script's output to the user:
   - Highlight total tokens, **Input (new)**, **Cache read**, **Cache write / cold fills**, and **Output+think** separately—never lump cache reads and cache writes together.
   - Call out per-model cache hit rates and any **Cache & Quota Burn Insights** flagged by the script (low hit rates, mid-session cache resets from model switches or TTL expiry, or top cost-equivalent drivers).
   - If `--quota` was requested, include the remaining weekly and 5-hour limits and reset times.
