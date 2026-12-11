#!/usr/bin/env bash
#
# PostToolUse hook on Edit/Write/MultiEdit: name the writing tics in the prose just
# written (scripts/tics.py), so the agent can rephrase them before anyone reviews.
# The edit has already happened, so this only gives feedback: exit 2 puts stderr in
# front of the agent, and nothing is undone. Pre-push and CI check the branch diff.
#
# Fails open: without the venv, or on a payload it can't read, it stays quiet.
#
set -uo pipefail

project="${CLAUDE_PROJECT_DIR:-$PWD}"
[[ -x "$project/.venv/bin/python" ]] || exit 0
exec "$project/.venv/bin/python" "$project/scripts/tics.py" --hook
