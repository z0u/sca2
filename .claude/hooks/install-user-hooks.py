#!/usr/bin/env -S python3 -I
"""Register this repo's hooks as user-level hooks, for cloud project threads.

A cloud thread in a Claude Code project runs from the folder above the clones,
and by design it runs none of a repository's `.claude/settings.json` hooks
(https://code.claude.com/docs/en/claude-projects.md, "What threads pick up from
your repositories"). It does read `~/.claude/settings.json` in the container,
and reloads it on change. So this script copies the repo's hooks there, each
command pinned to this clone with `CLAUDE_PROJECT_DIR`.

Run it from the cloud environment's setup script, which runs after the clone
and before Claude starts, so even SessionStart fires:

    for r in sca2; do
        s="$r/.claude/hooks/install-user-hooks.py"
        if [ -f "$s" ]; then python3 -I "$s" || echo "install-user-hooks failed: $r"; fi
    done

The setup script starts in the folder that holds the clones, so the loop names
each repo that should run its hooks in threads. A missing script is skipped, and
a failing one only warns, so the session still starts.

Or run it by hand mid-session: tool and subagent hooks take effect on the next
call, and SessionStart can then be run by hand (see session-start.sh).

Each copied command first checks whether Claude Code already runs the repo's own
hooks (a session started inside the repo, outside a project), and steps aside if
so, so a setup script shared with single-repo sessions doesn't run hooks twice.
Re-running replaces this repo's earlier entries, so it is idempotent.
"""

import json
import shlex
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
USER_SETTINGS = Path.home() / ".claude" / "settings.json"
TAG = f"# user-hooks:{REPO}"

# Claude Code already runs the repo hooks when the session's project dir holds a
# settings file and the session isn't a project thread; then step aside.
GUARD = '[ -z "$CLAUDE_CODE_PROJECTS_SESSION" ] && [ -f "$CLAUDE_PROJECT_DIR/.claude/settings.json" ] && exit 0; '


def pinned(command: str) -> str:
    return f"{GUARD}export CLAUDE_PROJECT_DIR={shlex.quote(str(REPO))}; {command} {TAG}"


def is_ours(group: dict) -> bool:
    return any(TAG in h.get("command", "") for h in group.get("hooks", []))


def main() -> int:
    repo_hooks = json.loads((REPO / ".claude" / "settings.json").read_text()).get("hooks", {})
    settings = json.loads(USER_SETTINGS.read_text()) if USER_SETTINGS.exists() else {}
    hooks = settings.setdefault("hooks", {})

    for event in list(hooks):
        hooks[event] = [g for g in hooks[event] if not is_ours(g)]
        if not hooks[event]:
            del hooks[event]

    count = 0
    for event, groups in repo_hooks.items():
        for group in groups:
            copied = {
                **group,
                "hooks": [
                    {**h, "command": pinned(h["command"])} if h.get("type") == "command" else h
                    for h in group.get("hooks", [])
                ],
            }
            hooks.setdefault(event, []).append(copied)
            count += len(copied["hooks"])

    USER_SETTINGS.parent.mkdir(parents=True, exist_ok=True)
    USER_SETTINGS.write_text(json.dumps(settings, indent=2) + "\n")
    print(f"install-user-hooks: {count} hooks from {REPO} -> {USER_SETTINGS}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
