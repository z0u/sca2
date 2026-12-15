---
status: done
tags: [reports]
opened: 2026-10-28
closed: 2026-12-15
---
# Writing tics to remove from report prose

These are writing tics.

Rewrite prose to remove (or massively reduce) them. These are all listed in the text-lint skill, so may be resolved by the point above.

- carry e.g. "Where redness is readable is carried over from ex-2.1.6" -> "We measure where redness is readable, [like/as we did] in ex-2.1.6";
- read [as], in the sense of "interpret" or "understand", e.g. "so read it as 'no better' rather than 'worse'." -> "so we interpret this as 'no better' rather than 'worse'." Test: if "interpret"/"take"/"understand" substitutes cleanly, rewrite it. Other senses are fine — literal reading (files, papers, axes), and extracting a measurement ("read redness off the residual stream", "readout layer").
- readable, applied to a representation, e.g. "where redness is readable at op1" -> "where redness is decodable at op1" or "how strongly redness is encoded at op1". Prefer "decodable"/"recoverable" for the probe's side and "encoded"/"carried" for the model's side.
- gap, a in "measurable difference", e.g. "the median gap between the nearest name and the second-nearest" -> "the median distance between the nearest and second-nearest names"
- wrinkle, hair

## Notes

**2026-12-13, housekeeping** — The guides and docstrings are done, and new prose is checked. A style pass removed these tics from the skills and agent specs (#392, #395) and from the `sca` and `mini` docstrings (#398, #399). `scripts/tics.py` (#394) names them in added lines, through an edit hook, the pre-push hook, and CI, so new report text no longer adds them. The report prose already written still has them: `uv run python scripts/tics.py --files $(git ls-files 'docs/*.py')` lists about 2,100 hits today, one per line with its path. Two of the tics above are outside the check: "gap", which `tics.py` leaves to reviewers because it is often literal, and "readable", which is in neither `tics.py` nor the `text-lint` list (about 40 uses in `docs/`). Rewriting published reports means re-publishing them, so this could go with [the D2.1 prose pass](./run-writing-style-prose-simlifier-text-lint.md), which already plans a batch.

**2026-12-15, closed** — Set aside for the older report prose. Those reports are published and long, so a rewrite isn't worth re-publishing them all. The guides, docstrings and new prose are covered, as the note above says.
