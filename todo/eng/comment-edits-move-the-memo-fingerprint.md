---
status: open
tags: [memoization]
opened: 2026-12-18
---
# A comment-only edit moves the memo fingerprint

The code fingerprint drops docstrings (`mini.memo._without_docstrings`, from [the docstring item](docstring-edits-move-the-memo-fingerprint.md)) but keeps comments, on the reasoning that a changed comment usually comes with changed code. A case on 2026-12-15 didn't fit that reasoning. ty 1.0 renamed some rules, so two `# ty: ignore[...]` comments needed new names with no code change at all. One is in `src/utils/lr_finder/lr_finder.py`, which `find_lr` in ex-2.2.17 reaches through an import inside its body; the other is in pack-hlo's `inspect_packs`. Editing either comment would have made those results stale, so PR #404 turned the rules off for those files in `pyproject.toml` instead.

Proposal: leave comments out of the fingerprint as well. Blank them line by line, as `_without_docstrings` does, so line numbers still match the file; `tokenize` finds `COMMENT` tokens without touching strings that contain `#`. Pragmas (`# ty:`, `# noqa`, `# type:`) go too: none changes what a task computes here, and a pragma that did would be rare.

Give it an opt-out in `[tool.mini]` that names file patterns, for example `fingerprint-comments = ["src/legacy/**"]`: comments in matching files stay in the fingerprint, and comments everywhere else are left out. A project that wants the stricter rule everywhere lists `"**"`. The patterns would match paths relative to the project root.

## Things to settle

- **Rollout.** Changing the scheme moves the fingerprint of every task whose collected source has a comment, which is most of them. Reports read published refs, so nothing re-runs until an experiment is ticked, but `mini run` would then find those results stale. `--keep-stale-done` keeps them, as after PR #354. [Published sweeps are one tick from a re-run](published-sweeps-one-tick-from-rerun.md) covers the same risk. Landing this together with another scheme change would mean one round of stale results instead of two.
- **Where it applies.** The same five sites as `_without_docstrings`. As there, a value's JSON encoding must not go through it.
- **Tests.** `tests/mini/test_fingerprint.py::test_docstring_edits_do_not_invalidate` asserts that a comment edit moves the fingerprint. That case would flip, and the opt-out needs cases of its own: a matching file keeps its comments, a file outside the patterns drops them.
- **The overrides.** After this change, the `[[tool.ty.overrides]]` blocks for `lr_finder.py` and pack-hlo can go, with the comments renamed in place. The ex-2.2.21 override stays until that report is next republished, since its constraint is the publish check rather than the fingerprint.
