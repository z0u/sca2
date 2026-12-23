---
status: done
tags: [cli, terminology]
opened: 2026-07-27
closed: 2026-12-22
---
# "Cell" vs "condition" terminology split

Report prose now says "condition" for one sweep item, reserving "cell" for visual elements (heatmap/table cells). The `mini` library still says "cell" throughout (`orchestration.py`, `__main__.py` monitor output, docstrings). Decide whether to rename the library term to match — it touches CLI output and docs, so it's a deliberate rename, not a sweep-through.

## Notes

**2026-12-15, housekeeping** — The style pass on the `mini` docstrings ([PR #399](https://github.com/z0u/sca2/pull/399)) changed wording only and left the term alone: `src/mini/__main__.py` still says "cell" for a sweep item in its throughput and outlier code, and so does `orchestration.py`. The decision is still open.

**2026-12-19, decided in review** — Do the rename. First, an analysis of what it touches beyond prose, to learn whether it has to land while no experiments are running: names that reach a task fingerprint, field names in stored records and manifests, CLI output that skills or scripts parse, and memo or run state that a running experiment reads back.

**2026-12-22, tech debt** — Done, under the word "task" rather than "condition". A `ctx.map` item is whatever its args make it (a run, a condition, a prep shard), and `mini` already calls each one a task: it has a task record, a key, and a `retry --key`. The analysis found nothing beyond prose. No identifier, stored record field, or manifest key in `src/mini` names a sweep item "cell"; the remaining uses are Python closure cells in `memo.py`, literate-script cells in `mini.lit`, and table cells. `src/mini` is outside the code fingerprint (`mini.memo._is_project_file` excludes it), so no task fingerprint moves. The CLI change is two `--help` strings, which nothing parses. So the rename could land while experiments run. Left alone on purpose: the legacy `metrics["cells"]` key and `cells/` checkpoint directories in the `docs/m2` experiments, which a fingerprint and stored results reach (the `style-terms` footnote already allows the key).
