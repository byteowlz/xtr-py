# Agent Guidelines for xtr-py

## Issue Tracking with bd (beads)

**IMPORTANT**: This project uses **bd (beads)** for ALL issue tracking. Do NOT use markdown TODOs, task lists, or other tracking methods.

### Why bd?

- Dependency-aware: Track blockers and relationships between issues
- Git-friendly: Auto-syncs to JSONL for version control
- Agent-optimized: JSON output, ready work detection, discovered-from links
- Prevents duplicate tracking systems and confusion

### Quick Start

**Check for ready work:**
```bash
bd ready --json
```

**Create new issues:**
```bash
bd create "Issue title" -t bug|feature|task -p 0-4 --json
bd create "Issue title" -p 1 --deps discovered-from:bd-123 --json
```

**Claim and update:**
```bash
bd update bd-42 --status in_progress --json
bd update bd-42 --priority 1 --json
```

**Complete work:**
```bash
bd close bd-42 --reason "Completed" --json
```

### Issue Types

- `bug` - Something broken
- `feature` - New functionality
- `task` - Work item (tests, docs, refactoring)
- `epic` - Large feature with subtasks
- `chore` - Maintenance (dependencies, tooling)

### Priorities

- `0` - Critical (security, data loss, broken builds)
- `1` - High (major features, important bugs)
- `2` - Medium (default, nice-to-have)
- `3` - Low (polish, optimization)
- `4` - Backlog (future ideas)

### Workflow for AI Agents

1. **Check ready work**: `bd ready` shows unblocked issues
2. **Claim your task**: `bd update <id> --status in_progress`
3. **Work on it**: Implement, test, document
4. **Discover new work?** Create linked issue:
   - `bd create "Found bug" -p 1 --deps discovered-from:<parent-id>`
5. **Complete**: `bd close <id> --reason "Done"`
6. **Commit together**: Always commit the `.beads/issues.jsonl` file together with the code changes so issue state stays in sync with code state

### Auto-Sync

bd automatically syncs with git:
- Exports to `.beads/issues.jsonl` after changes (5s debounce)
- Imports from JSONL when newer (e.g., after `git pull`)
- No manual export/import needed!

### MCP Server (Recommended)

If using Claude or MCP-compatible clients, install the beads MCP server:

```bash
pip install beads-mcp
```

Add to MCP config (e.g., `~/.config/claude/config.json`):
```json
{
  "beads": {
    "command": "beads-mcp",
    "args": []
  }
}
```

Then use `mcp__beads__*` functions instead of CLI commands.

### Important Rules

- ✅ Use bd for ALL task tracking
- ✅ Always use `--json` flag for programmatic use
- ✅ Link discovered work with `discovered-from` dependencies
- ✅ Check `bd ready` before asking "what should I work on?"
- ❌ Do NOT create markdown TODO lists
- ❌ Do NOT use external issue trackers
- ❌ Do NOT duplicate tracking systems

For more details, see README.md and QUICKSTART.md.

## Build/Test Commands

- **Install dependencies**: `uv sync`
- **Run CLI**: `uv run gepa-tui` or `uv run python gepa_cli.py`
- **Run all tests**: `uv run python -m unittest discover tests`
- **Run single test**: `uv run python -m unittest tests.test_scoring.PrecisionRecallMetricTest.test_exact_match_scores_perfect`
- **Add dependency**: `uv add <package-name>`

## Code Style

- **Imports**: Standard library first, third-party second, local last; blank lines between groups
- **Formatting**: 4-space indentation, max 120 chars/line (soft limit)
- **Types**: Use type hints from `typing` module; prefer `str | None` over `Union[str, None]` (Python 3.12+)
- **Naming**: `snake_case` for functions/variables, `PascalCase` for classes, `UPPER_CASE` for constants
- **Strings**: Double quotes for strings; triple double-quotes for docstrings
- **Docstrings**: Use at module/class/function level; brief one-liners or detailed multi-line with description
- **Error handling**: Use try/except with specific exceptions; log warnings with `console.print()` from rich
- **Comments**: Use sparingly; prefer self-documenting code; `# noqa:` for intentional lint suppressions

## Project-Specific

- CLI uses **rich** for formatting; prefer `console.print()` over `print()`
- Config via `.env` file loaded with `python-dotenv`
- Paths use `pathlib.Path` with XDG-compliant defaults: `~/.local/share/xtr/`, `~/.local/state/xtr/`
- Main CLI is `gepa_cli.py`; evaluation metric in `metrics/scoring.py` uses precision/recall with F-beta
