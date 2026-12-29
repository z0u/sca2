#!/usr/bin/env bash
#
# PreToolUse hook: the fallback for the git pre-push hook (scripts/hooks/pre-push),
# in a checkout where git won't run it. It steps aside when git will.
#
# The git hook runs during the push, after the earlier parts of a command such as
# `sed … && git commit … && git push`. This hook runs before the whole command, so it
# judges the tree as it was before the fix and refuses the command, fix included.
# `./go install` and the web session-start hook set `core.hooksPath`, which makes git
# run the checks instead; this fallback covers containers set up before that.
#
# Soft by design: `--no-verify` in the command skips it, as it skips the git hook, and
# it allows the command if jq or git is missing.
#
set -uo pipefail

payload="$(cat)"

# Read the command out of the tool payload. If jq is missing, fail open.
command -v jq >/dev/null 2>&1 || exit 0
cmd="$(printf '%s' "$payload" | jq -r '.tool_input.command // ""')"

# The PreToolUse matcher only scopes us to the Bash tool (it matches tool names,
# not the command), so the `git push` filtering has to happen here.
case "$cmd" in
    *'git push'*) ;;
    *) exit 0 ;;
esac
case "$cmd" in
    *'--no-verify'*) exit 0 ;;
esac

project="${CLAUDE_PROJECT_DIR:-$PWD}"
cd "$project" 2>/dev/null || exit 0
command -v git >/dev/null 2>&1 || exit 0

# Git will run a pre-push hook of its own (core.hooksPath, or one in .git/hooks):
# leave the checks to it.
hook="$(git rev-parse --git-path hooks/pre-push 2>/dev/null || true)"
[[ -n "$hook" && -x "$hook" ]] && exit 0

[[ -x scripts/hooks/pre-push ]] || exit 0
if ! out="$(scripts/hooks/pre-push < /dev/null 2>&1)"; then
    {
        echo "$out"
        echo
        echo 'This check ran before the command did. If the command also fixes the problem,'
        echo 'run the fix in a separate call first. `git config core.hooksPath scripts/hooks`'
        echo 'moves the check into the push itself, after the rest of the command.'
    } >&2
    exit 2
fi
exit 0
