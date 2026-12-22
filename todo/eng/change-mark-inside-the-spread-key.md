---
status: done
tags: [print, lit]
opened: 2026-12-14
closed: 2026-12-20
---
# Change mark inside the spread key renders as a stray block

In a print made with `--since`, a caption that ends with the key from `spread_key()` ("Each value is median, max over min, over the runs") shows a small highlighted block between the key and the word after it. Seen in the E7 table caption of the masking-scout print of 2026-12-11, where the whole caption was new.

The inline change highlight seems to wrap the stacked `sup`/`sub` pair of the key and pick up its box. A fix would either skip the highlight inside `.spread` spans or mark the caption as one changed block.

To reproduce: `./go render docs/m2/masking-scout/report.py -o .mini/prints/masking-scout.pdf --since 0901b59` and look at the caption of the E7 table.

## Notes

**2026-12-20, tech debt** — The stray block was a change bar, not a highlight. `.spread-bounds` has `position: relative` (to lift the stacked pair a little), so it became the containing block of a bar inserted in its `max` or `min`, and the bar's `right` offset put it beside the key instead of at the edge of the paper. A bar for a word inside a positioned element now goes just after the outermost such element in its block, so it is on the same line, at the edge. Checked on the reproduction above: the block is gone and the caption has its bar in the margin.
