---
status: open
tags: [cli, terminology]
opened: 2026-07-27
---
# "Cell" vs "condition" terminology split

Report prose now says "condition" for one sweep item, reserving "cell" for visual elements (heatmap/table cells). The `mini` library still says "cell" throughout (`orchestration.py`, `__main__.py` monitor output, docstrings). Decide whether to rename the library term to match — it touches CLI output and docs, so it's a deliberate rename, not a sweep-through.

## Notes

**2026-12-15, housekeeping** — The style pass on the `mini` docstrings ([PR #399](https://github.com/z0u/sca2/pull/399)) changed wording only and left the term alone: `src/mini/__main__.py` still says "cell" for a sweep item in its throughput and outlier code, and so does `orchestration.py`. The decision is still open.
