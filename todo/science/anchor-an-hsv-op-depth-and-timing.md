---
status: open
tags: [D2.3, anchoring, representations, probes]
opened: 2026-12-29
---
# Anchor an HSV op: where would the evidence be written, and when?

Evidence for `difference` is usually written at slice 1: block 1 gathers the operands into each example answer and can compare them with the answer there (the [block1-edit](/docs/m2/block1-edit/report.py) experiment). The HSV ops may differ on two counts, and anchoring one of them would test whether the recipe depends on an op that is easy in both.

Depth. An HSV op needs the same comparison, and the colors in HSV terms first. If the embedding table learns each color's hue, saturation, and value, block 1 can still do the comparison and the evidence could stay at slice 1. If the MLP of block 1 computes them, the comparison waits for block 2 and the evidence would first appear at slice 2. Hue is the least linear in RGB, so it seems the most likely to move; value is close to a maximum over the channels and may not move at all.

Timing. Every run learns the HSV ops in one step after a plateau, somewhere between epoch 60 and 300 (most by 200), with or without masks. The pull is at full weight by about epoch 40. So for a long stretch the pull would ask for evidence the model can't yet produce. That might end in a latch onto something cheaper, as with the lean in the embedding table, or the pull might give the model a reason to form the HSV features sooner and shorten the plateau.

A first step needs no training: probe each slice for the op at the example answers on stored checkpoints of unanchored and anchored runs, `difference` beside each HSV op, and on kept checkpoints either side of the HSV step where a run has them. That shows where and when the evidence becomes readable in a model that was never asked to place it.

The probes would then set a hypothesis for an anchored run: which slice to pull at, and whether to hold the pull back until the op is learned. Anchoring `hue-hsv` and `value-hsv` on the recipe of record at a few seeds would be the smallest test.

Related: [reference-models-for-each-anchored-op](./reference-models-for-each-anchored-op.md) plans to anchor each op in turn for the landing and the spill, and this item could choose which ops go first. [give-lightness-its-own-axis](./give-lightness-its-own-axis.md) concerns the same plateau from the side of the embedding table.
