# Shared agent skills

- [Nano Hunyuan 3D assets](skills/nano-hunyuan-3d-assets/SKILL.md) contains the Colab reconstruction and Blender finishing workflow for plush characters and organic 3D assets.
- [Antigravity Usage](skills/antigravity-usage/SKILL.md) analyzes local Antigravity App and `agy` CLI token usage, cache hit rates (separating cache reads from cache writes/cold fills), per-model/per-project/per-source breakdowns, and optional live quota status via `scripts/analyze_usage.py` (non-interactive CLI mode for agents/scripts; interactive TUI with Today/Weekly/Monthly/Yearly/All-time, Model, Project, Daily Trend, and Sessions views when run directly in a terminal).

Use the same checkout for both agents. On Windows, create a directory junction named `nano-hunyuan-3d-assets` in each of `~/.codex/skills` and `~/.gemini/config/skills`, with both junctions targeting this checkout's `skills/nano-hunyuan-3d-assets` folder. Back up any existing independent copies before switching. Reload the agent sessions to refresh discovery.

```powershell
$checkout = 'C:/path/to/my-skills'
$target = Join-Path $checkout 'skills/nano-hunyuan-3d-assets'
New-Item -ItemType Junction -Path (Join-Path $env:USERPROFILE '.codex/skills/nano-hunyuan-3d-assets') -Target $target
New-Item -ItemType Junction -Path (Join-Path $env:USERPROFILE '.gemini/config/skills/nano-hunyuan-3d-assets') -Target $target
```

Keep identity files, Colab credentials, game references and generated models in their own locations. The skill takes project paths as inputs.
