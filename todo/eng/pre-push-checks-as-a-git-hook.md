---
status: done
tags: [tooling, publishing]
opened: 2026-12-29
closed: 2026-12-29
---
# Run the pre-push checks as a git hook, so a command that fixes and pushes goes through

`.claude/hooks/pre-push-check.sh` is a Claude Code PreToolUse hook. It matches any Bash command that contains `git push` and checks the tree *before the command runs*. So a command like `sed … && git commit … && ./go publish … && git push` is judged on the tree as it was before the fix, the commit, and the publish, and the whole command is refused, fix included. The agent then has to split the command up and run the fix on its own first. It comes up often with the tic check and the publish check: the task-gradient thread hit it three times in one push.

The idea: move the checks into a real git `pre-push` hook (say `.githooks/pre-push`, enabled with `git config core.hooksPath .githooks`). Git runs it during the push itself, after the earlier parts of the same command, against the commits being pushed. The guarantees stay the same (lint, format and types, unpublished reports, runaway edits, tics), `git push --no-verify` still bypasses it, and a refusal still reaches the agent as the stderr of a failed push. It would cover people pushing from a terminal too, and the CI steps stay as they are.

To check:

- The cloud setup script, or `./go install`, needs to set `core.hooksPath` in every container, the way the setup script now copies the Claude hooks (see "Hooks in project threads" in `eng/operations.md`). A container without it would push unchecked, and CI would still catch the problem, later.
- Consider what the change could make worse. The PreToolUse form may have been chosen on purpose: one recollection is that agents reaching a blocked push late in a task had to revisit finished work, which was frustrating. Look for the reason (`git log` on the hook, `eng/`) before moving it.
- Keep the PreToolUse hook only as a fallback that steps aside when `core.hooksPath` is set, or drop it.
- A git hook's output arrives inside a failed push, not as a hook message. Check that the refusal text (what to fix, how to bypass) still reads clearly there.

A smaller interim step: have the current hook's refusal say "if this command also fixes the problem, run the fix in a separate call first".

## Notes

**2026-12-29, tech-debt routine** — Done. The checks moved to `scripts/hooks/pre-push`, next to the existing `pre-commit`. `./go install` now sets `core.hooksPath scripts/hooks` in place of symlinks into `.git/hooks` (so worktrees get the hooks too), and `session-start.sh` sets it in web containers, beside `blame.ignoreRevsFile`. The pre-commit hook steps aside when `node_modules` has no lint-staged, since web containers skip `npm ci`. `pre-push-check.sh` stays as a fallback: it steps aside when git has a pre-push hook to run, and otherwise runs the same script and adds the "run the fix in a separate call" hint. I couldn't find the reason the check was first written as a PreToolUse hook (the clone is shallow, and `eng/` doesn't say); the blocked-push-late concern applies to both forms equally, since both refuse at the push. Checked by hand against a local bare remote: a lint failure refuses the push, a fix-commit-push in one command goes through, and a delete-only push skips the checks.
