---
status: open
priority: high
tags: [D2.3, anchoring, representations, probes]
opened: 2026-12-29
---
# Anchor an HSV op: where would the evidence be written, and when?

Evidence for `difference` is usually written at slice 1: block 1 gathers the operands into each example answer and can compare them with the answer there (the [block1-edit](/docs/m2/block1-edit/report.py) experiment). The HSV ops may differ on two counts, and anchoring one of them would test whether the recipe depends on an op that is easy in both.

Depth. An HSV op needs the same comparison, and the colors in HSV terms first. If the embedding table learns each color's hue, saturation, and value, block 1 can still do the comparison and the evidence could stay at slice 1. If the MLP of block 1 computes them, the comparison waits for block 2 and the evidence would first appear at slice 2. The three ops rise within 20 epochs of each other in about three runs in five, which suggests one shared computation, and block 1 seems a likely place for it. Where they part, `hue-hsv` usually rises first (by 20 epochs or more in about a third of the stored routed runs) and `value-hsv` almost never does, so hue may use something the other two wait for.

Timing. Every run learns the HSV ops in one step after a plateau, somewhere between epoch 60 and 300 (most by 200), with or without masks. The pull is at full weight by about epoch 40. So for a long stretch the pull would ask for evidence the model can't yet produce. That might end in a latch onto something cheaper, as with the lean in the embedding table, or the pull might give the model a reason to form the HSV features sooner and shorten the plateau.

A first step needs no training: probe each slice for the op at the example answers on stored checkpoints of unanchored and anchored runs, `difference` beside each HSV op, and on kept checkpoints either side of the HSV step where a run has them. That shows where and when the evidence becomes readable in a model that was never asked to place it.

The probes would then set a hypothesis for an anchored run: which slice the evidence is written at, and whether the pull should wait until the op is learned. Ideally the pull finds the slice itself, pooled over slices as well as positions (`AnchorSpec.pool_slices`, with `slice_tau` for a softer pool over slices), and the probes say where it ought to settle. For `difference` that pool settled on block 4 on three seeds of four, and on the fourth it aligned only at the query answer ([slice-terms](/docs/m2/slice-terms/report.py)), so the placement would need watching. That happens because $\alpha$ for `difference` keeps rising after slice 1, where it has about half its final value. So the prediction is about the profile over slices: if block 1 computes the HSV features, anchored `hue-hsv` would sit near the other ops at slice 1 and join `difference` from slice 2; if the embedding table holds them, the two profiles would match from slice 1. Anchoring `hue-hsv` and `value-hsv` on the recipe of record at a few seeds would be the smallest test.

Related: [reference-models-for-each-anchored-op](./reference-models-for-each-anchored-op.md) plans to anchor each op in turn for the landing and the spill, and this item could choose which ops go first. [give-lightness-its-own-axis](./give-lightness-its-own-axis.md) concerns the same plateau from the side of the embedding table.
